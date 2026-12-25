"""Wrapper for every LLM call: cache, budget, validation, one retry, call log.

    from providers import groq_call
    from llm_cache import Runner
    runner = Runner(call=groq_call, cache_dir="cache/llm", log_path="cache/llm_calls.jsonl",
                    max_calls=600, max_tokens=3_000_000, max_cost_usd=8.0, price_per_mtok=(0.15, 0.60))
    result = runner.run(model="openai/gpt-oss-120b", system=SYSTEM, user=USER, schema=SCHEMA,
                        validate=my_check, attachments=None)

`call(model, system, user, schema, attachments) -> {"obj", "raw", "in", "out", "cached"[, "model", "usd"]}`
is the provider piece (providers.py: Groq/Gemini/Bedrock; claude_provider.py: Claude).
Everything else is provider-independent:

  * Cache key = sha256(model + system + user + schema + attachment bytes). Changing the
    prompt, schema, model or image is a new key, never a silent replay of an old answer.
    The final run reproduces outputs offline with zero calls (offline=True raises on a miss).
    batch.py writes its results into the same cache, so batch and live runs share it.
  * Put the fixed text (rules, schema, few-shot examples) in `system` and the item in `user`:
    providers cache identical prompt PREFIXES (Groq gpt-oss automatically, Gemini implicitly
    above a minimum size), which cuts cost and latency on repeated calls.
  * Budget is checked BEFORE each call; crossing it raises BudgetExceeded. The cache is the
    checkpoint, so a rerun resumes where it stopped.
  * validate(obj) returns a list of problems. On problems the call is retried once with them
    fed back; if still invalid the result is marked invalid, never coerced into a default.
  * Every real call is appended to the log with tokens, cached tokens, cost and latency,
    which is what the usage/cost report is generated from.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


class BudgetExceeded(RuntimeError):
    pass


class CacheMiss(RuntimeError):
    pass


def cache_key(model: str, system: str, user: str, schema: dict | None, attachments=None) -> str:
    h = hashlib.sha256(json.dumps([model, system, user, schema], sort_keys=True, ensure_ascii=False).encode())
    for data, mime in attachments or []:
        h.update(mime.encode())
        h.update(hashlib.sha256(data).digest())
    return h.hexdigest()


@dataclass
class Runner:
    call: Callable
    cache_dir: str = "cache/llm"
    log_path: str = "cache/llm_calls.jsonl"
    max_calls: int = 1000
    max_tokens: int = 5_000_000
    max_cost_usd: float = 10.0
    price_per_mtok: tuple[float, float] = (0.0, 0.0)
    offline: bool = False
    spent: dict = field(default_factory=lambda: {"calls": 0, "tokens": 0, "usd": 0.0})

    def _check_budget(self) -> None:
        s = self.spent
        if s["calls"] >= self.max_calls or s["tokens"] >= self.max_tokens or s["usd"] >= self.max_cost_usd:
            raise BudgetExceeded(f"budget reached: {s}")

    def _real_call(self, model, system, user, schema, attachments) -> dict:
        self._check_budget()
        t0 = time.perf_counter()
        res = self.call(model, system, user, schema, attachments)
        # An adapter that knows its own cache/batch pricing reports "usd"; else flat rates.
        usd = res.get("usd", res["in"] / 1e6 * self.price_per_mtok[0] + res["out"] / 1e6 * self.price_per_mtok[1])
        self.spent["calls"] += 1
        self.spent["tokens"] += res["in"] + res["out"]
        self.spent["usd"] += usd
        Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mode": "live",
                                "model": res.get("model", model), "in": res["in"], "out": res["out"],
                                "cached_in": res.get("cached", 0), "usd": round(usd, 6),
                                "latency_s": round(time.perf_counter() - t0, 3)}) + "\n")
        return res

    def run(self, model: str, system: str, user: str, schema: dict | None = None,
            validate: Callable[[dict], list[str]] | None = None, attachments=None) -> dict:
        key = cache_key(model, system, user, schema, attachments)
        path = Path(self.cache_dir) / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if self.offline:
            raise CacheMiss(f"no cached response for key {key[:12]}")

        def problems_of(res):
            if res["obj"] is None:
                return ["output was not valid JSON"]
            return validate(res["obj"]) if validate else []

        res = self._real_call(model, system, user, schema, attachments)
        problems = problems_of(res)
        if problems:
            retry_user = user + "\n\nYour previous answer was rejected:\n- " + "\n- ".join(problems) + \
                "\nReturn a corrected answer that fixes every listed problem."
            res = self._real_call(model, system, retry_user, schema, attachments)
            problems = problems_of(res)

        result = {"ok": not problems, "output": res["obj"], "problems": problems,
                  "raw": res["raw"] if problems else None, "model": res.get("model", model), "key": key}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        return result
