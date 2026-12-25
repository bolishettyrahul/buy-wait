"""Provider clients, call accounting, and the budget that stops a runaway loop.

Two providers, one shape: each call returns (parsed_json, CallRecord). Every call
is recorded with tokens and latency whether it succeeded or not - that record is
the only debugging surface once a run is over, and it is what evaluation/usage.py
turns into the mandatory usage_report.md.

Secrets come from the environment (AGENTS.md 6.4). A gitignored .env at the repo
root is loaded into it first, but never overrides a variable already exported.
Nothing in this module writes a key to disk or into a record.
"""
from __future__ import annotations

import json
import re
import os
import time
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = REPO_ROOT / "cache"
CALL_LOG = CACHE_DIR / "llm_calls.jsonl"


def _load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """KEY=VALUE lines into os.environ. Exported variables win; '#' starts a comment
    (a whole line, or after whitespace in an unquoted value)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        value = value.strip()
        if value[:1] in ("'", '"'):
            value = value[1:].split(value[0], 1)[0]
        else:
            value = re.split(r"\s+#", " " + value, maxsplit=1)[0].strip()
        if value:
            os.environ.setdefault(name.strip(), value)


_load_dotenv()

GROQ_MODEL = "openai/gpt-oss-20b"
GEMINI_MODEL = "gemini-2.5-flash"

# The free-tier cap is per project PER MODEL - the 429 names it as
# GenerateRequestsPerDayPerProjectPerModel, 20 requests/day for 2.5-flash, which
# is fewer than the 16 images plus any re-run. One exhausted model must not end
# the run, so the reader steps down this ladder and usage_report.md names
# whichever models were actually used.
GEMINI_LADDER = (GEMINI_MODEL, "gemini-flash-lite-latest", "gemini-3.1-flash-lite")

# Free-tier list prices are 0.00, but the usage report must state a cost, so we
# price the run at the published paid rates for the same models. USD per 1M tokens.
PRICING = {
    GROQ_MODEL: (0.10, 0.50),
    GEMINI_MODEL: (0.30, 2.50),
    "gemini-flash-lite-latest": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    # Bedrock on-demand, us-east-1, as published October 2026.
    "deepseek.v3.2": (0.62, 1.85),
    "qwen.qwen3-235b-a22b-2507": (0.22, 0.88),
    "zai.glm-5": (1.00, 3.20),
    "moonshotai.kimi-k2.5": (0.60, 3.00),
    "minimax.minimax-m2.5": (0.30, 1.20),
    "mistral.mistral-large-3-675b-instruct": (0.50, 1.50),
    "openai.gpt-oss-20b": (0.07, 0.30),
}


def should_retire_model(exc: Exception) -> bool:
    """True when the fault is the MODEL, not this request, so retrying it is waste.

    Two shapes qualify: a spent daily cap (429 RESOURCE_EXHAUSTED - the free tier
    allows 20 generate_content calls per model per day) and a model that is gone
    or unreachable (404 NOT_FOUND, 503 UNAVAILABLE). Both mean every remaining
    image would hit the same wall, so the caller retires this model and steps to
    the next rung instead of paying for the same error sixteen times.
    """
    text = str(exc)
    return any(code in text for code in
               ("RESOURCE_EXHAUSTED", "429", "NOT_FOUND", "404", "UNAVAILABLE", "503"))


class BudgetExceeded(RuntimeError):
    """Raised between calls, never mid-call, so the cache is always consistent."""


@dataclass
class CallRecord:
    provider: str
    model: str
    purpose: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    attempt: int = 1
    ok: bool = True
    error: str = ""

    @property
    def cost_usd(self) -> float:
        rate_in, rate_out = PRICING.get(self.model, (0.0, 0.0))
        return (self.input_tokens * rate_in + self.output_tokens * rate_out) / 1_000_000


@dataclass
class Budget:
    """max_steps and a cost ceiling, checked BETWEEN calls.

    A loop that talks to a metered API without one of these is a defect: a retry
    storm on a 500 will happily burn a day's quota before anyone notices.
    """

    max_calls: int = 400
    max_tokens: int = 500_000
    max_cost_usd: float = 5.0
    # Which extraction produced these calls. AGENTS.md 6.5 wants the FINAL
    # full-dataset run reported, not every exploratory run ever made, so each
    # record carries the command it belongs to and when that command started.
    command: str = "unknown"
    run_id: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    calls: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    records: list[CallRecord] = field(default_factory=list)

    def record(self, rec: CallRecord) -> None:
        self.calls += 1
        self.tokens += rec.input_tokens + rec.output_tokens
        self.cost_usd += rec.cost_usd
        self.records.append(rec)

    def check(self) -> None:
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"call budget spent: {self.calls}/{self.max_calls}")
        if self.tokens >= self.max_tokens:
            raise BudgetExceeded(f"token budget spent: {self.tokens:,}/{self.max_tokens:,}")
        if self.cost_usd >= self.max_cost_usd:
            raise BudgetExceeded(f"cost budget spent: ${self.cost_usd:.4f}/${self.max_cost_usd}")

    def flush(self) -> None:
        """Append this run's records. Append-only: a resumed run keeps history."""
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with CALL_LOG.open("a", encoding="utf-8") as fh:
            for rec in self.records:
                fh.write(json.dumps({**asdict(rec), "cost_usd": rec.cost_usd,
                                     "command": self.command,
                                     "run_id": self.run_id}) + "\n")
        self.records.clear()


def _key(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(
            f"{name} is not set. Put it in the gitignored .env at the repo root "
            f"or export it in your shell; it is never committed."
        )
    return value


def _parse_json(text: str) -> dict:
    """Models occasionally wrap JSON in a fence despite being told not to."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(text)


# --- Message classification: Groq or Bedrock, same OpenAI chat shape ----------

def message_llm() -> tuple[str, str, Callable[..., tuple[dict, CallRecord]]]:
    """(provider, model, call) for message extraction, chosen by LLM_PROVIDER."""
    provider = os.environ.get("LLM_PROVIDER", "bedrock").strip().lower()
    if provider == "bedrock":
        return provider, _key("BEDROCK_MODEL_ID"), bedrock_json
    if provider == "groq":
        return provider, GROQ_MODEL, groq_json
    raise RuntimeError(f"LLM_PROVIDER must be 'bedrock' or 'groq', got {provider!r}")


BEDROCK_TIMEOUT_S = 120.0   # slowest healthy batch observed: ~25s (MiniMax M2.5)


def bedrock_base_url() -> str:
    region = os.environ.get("AWS_REGION", "").strip() or "us-east-1"
    return (os.environ.get("BEDROCK_BASE_URL", "").strip()
            or f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1")


def bedrock_json(system: str, user: str, schema: dict, purpose: str,
                 budget: Budget, model: str | None = None) -> tuple[dict, CallRecord]:
    """Bedrock's OpenAI-compatible endpoint, authenticated with a Bedrock API key."""
    from openai import OpenAI

    # Some Bedrock calls never return (seen 2026-10-21: a batch that normally takes
    # ~25s hung past 600s twice). The SDK default (600s x 3 attempts) turns one
    # stall into a 30-minute freeze; a stalled call fails fast here and the
    # caller's own retry-with-feedback loop takes over.
    client = OpenAI(api_key=_key("AWS_BEARER_TOKEN_BEDROCK"), base_url=bedrock_base_url(),
                    timeout=BEDROCK_TIMEOUT_S, max_retries=0)
    return _chat_json(client, "bedrock", model or _key("BEDROCK_MODEL_ID"),
                      system, user, _numbers_as_strings(schema), purpose, budget)


def _numbers_as_strings(schema):
    """Bedrock's constrained decoder corrupts decimals in "number" slots - with the
    schema enforced DeepSeek wrote 134640 for EUR 1346.40, and wrote "1346.40"
    without it (2026-10-21). Asking for strings sidesteps the decoder; the
    validator parses numeric strings losslessly and rejects anything else."""
    if isinstance(schema, list):
        return [_numbers_as_strings(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: _numbers_as_strings(v) for k, v in schema.items()}
    if out.get("type") == "number":
        out["type"] = "string"
    elif isinstance(out.get("type"), list):
        out["type"] = ["string" if t == "number" else t for t in out["type"]]
    return out


def groq_json(system: str, user: str, schema: dict, purpose: str,
              budget: Budget, model: str = GROQ_MODEL) -> tuple[dict, CallRecord]:
    from groq import Groq

    client = Groq(api_key=_key("GROQ_API_KEY"))
    return _chat_json(client, "groq", model, system, user, schema, purpose, budget)


def _chat_json(client, provider: str, model: str, system: str, user: str,
               schema: dict, purpose: str, budget: Budget) -> tuple[dict, CallRecord]:
    started = time.perf_counter()
    rec = CallRecord(provider, model, purpose)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            response_format={"type": "json_schema", "json_schema": {
                "name": "extraction", "schema": schema, "strict": True}},
            temperature=0.0,
        )
        rec.latency_s = time.perf_counter() - started
        rec.input_tokens = resp.usage.prompt_tokens
        rec.output_tokens = resp.usage.completion_tokens
        parsed = _parse_json(resp.choices[0].message.content or "")
    except Exception as exc:
        rec.latency_s = time.perf_counter() - started
        rec.ok = False
        rec.error = f"{type(exc).__name__}: {exc}"[:1500]  # quota errors carry the limit name; 300 chars cut it off
        budget.record(rec)
        raise
    budget.record(rec)
    return parsed, rec


# --- Gemini: one image at a time ---------------------------------------------

def gemini_json(system: str, prompt: str, image: Path, purpose: str,
                budget: Budget, model: str = GEMINI_MODEL) -> tuple[dict, CallRecord]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=_key("GEMINI_API_KEY"))
    started = time.perf_counter()
    rec = CallRecord("google", model, purpose)
    try:
        resp = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=image.read_bytes(), mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        rec.latency_s = time.perf_counter() - started
        usage = resp.usage_metadata
        rec.input_tokens = usage.prompt_token_count or 0
        rec.output_tokens = (usage.candidates_token_count or 0) + (
            getattr(usage, "thoughts_token_count", 0) or 0)
        parsed = _parse_json(resp.text or "")
    except Exception as exc:
        rec.latency_s = time.perf_counter() - started
        rec.ok = False
        rec.error = f"{type(exc).__name__}: {exc}"[:1500]  # quota errors carry the limit name; 300 chars cut it off
        budget.record(rec)
        raise
    budget.record(rec)
    return parsed, rec
