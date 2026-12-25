"""Batch APIs (Groq, Gemini, Claude): ~50% cheaper, async (hours, not seconds), results written into
the SAME content-addressed cache that llm_cache.Runner reads. So: batch the bulk run, then
run the pipeline with Runner(offline=False) - cached items replay, and only the few the batch
failed or that fail validation are called live (with the retry-with-feedback loop).

Requests file: JSONL, one item per line
    {"model": "...", "system": "...", "user": "...", "schema": {...} | null,
     "attachments": [{"path": "doc.png", "mime": "image/png"}]}      # attachments: Gemini only

    python scripts/batch.py groq   submit  requests.jsonl  --state state.json [--window 24h]
    python scripts/batch.py gemini submit  requests.jsonl  --state state.json
    python scripts/batch.py claude submit  requests.jsonl  --state state.json   # Message Batches
    python scripts/batch.py <provider> status   --state state.json
    python scripts/batch.py <provider> collect  --state state.json --cache-dir cache/llm \
                                                [--log cache/llm_calls.jsonl --price-in 0.075 --price-out 0.30]

Rules of thumb: dry-run 2 items through the batch path before submitting thousands; keep
the state file (job id + key map) under version control so a crashed session can collect
later; batch creation is not idempotent, so check `status` before resubmitting. Groq batch
covers openai/gpt-oss-*, llama-3.x and whisper; Gemini batch covers generateContent models
(one model per job); Claude batches take up to 100,000 requests / 256 MB, mixed models allowed,
and keep the same cache_control breakpoint so items share the cached system prefix.
Prices passed to collect should already be the batch (discounted) rates; Claude results carry
their own exact cost (cache reads/writes included), so its --price-* flags are ignored.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_cache import cache_key  # noqa: E402
from providers import _key, _parse, load_dotenv  # noqa: E402


def load_requests(path: str) -> list[dict]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            r["_att"] = [(Path(a["path"]).read_bytes(), a["mime"]) for a in r.get("attachments") or []]
            r["_key"] = cache_key(r["model"], r["system"], r["user"], r.get("schema"), r["_att"])
            items.append(r)
    return items


# --- Groq ---------------------------------------------------------------------------

def groq_submit(items: list[dict], work: Path, window: str) -> dict:
    from groq import Groq
    client = Groq(api_key=_key("GROQ_API_KEY"))
    lines = []
    for r in items:
        if r["_att"]:
            raise SystemExit("Groq batch here is text-only; send attachments through the Gemini batch")
        body = {"model": r["model"], "temperature": 0.0,
                "messages": [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}],
                "response_format": ({"type": "json_schema", "json_schema": {"name": "record", "schema": r["schema"], "strict": True}}
                                    if r.get("schema") else {"type": "json_object"})}
        lines.append(json.dumps({"custom_id": r["_key"], "method": "POST", "url": "/v1/chat/completions", "body": body}))
    path = work / "groq_batch_input.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    up = client.files.create(file=open(path, "rb"), purpose="batch")
    job = client.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions", completion_window=window)
    return {"provider": "groq", "job": job.id, "n": len(items)}


def groq_status(state: dict) -> str:
    from groq import Groq
    return Groq(api_key=_key("GROQ_API_KEY")).batches.retrieve(state["job"]).status


def groq_results(state: dict, work: Path):
    from groq import Groq
    client = Groq(api_key=_key("GROQ_API_KEY"))
    job = client.batches.retrieve(state["job"])
    if job.status != "completed":
        raise SystemExit(f"batch is {job.status}, not completed")
    for fid in filter(None, [job.output_file_id, getattr(job, "error_file_id", None)]):
        out = work / f"groq_{fid}.jsonl"
        client.files.content(fid).write_to_file(str(out))
        for line in out.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            body = ((rec.get("response") or {}).get("body")) or {}
            if not body.get("choices"):
                yield rec["custom_id"], None, json.dumps(rec.get("error") or rec)[:500], 0, 0, 0
                continue
            raw = body["choices"][0]["message"].get("content") or ""
            u = body.get("usage", {})
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            yield rec["custom_id"], _parse(raw), raw, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), cached


# --- Gemini -------------------------------------------------------------------------

def gemini_submit(items: list[dict], work: Path, window: str) -> dict:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=_key("GEMINI_API_KEY"))
    models = {r["model"] for r in items}
    if len(models) != 1:
        raise SystemExit(f"one Gemini batch job runs one model; got {sorted(models)}")
    lines = []
    for r in items:
        text = r["user"] if not r.get("schema") else f"{r['user']}\n\nReturn JSON matching this schema:\n{json.dumps(r['schema'])}"
        parts = [{"inline_data": {"mime_type": m, "data": base64.b64encode(b).decode()}} for b, m in r["_att"]] + [{"text": text}]
        lines.append(json.dumps({"key": r["_key"], "request": {
            "contents": [{"role": "user", "parts": parts}],
            "system_instruction": {"parts": [{"text": r["system"]}]},
            "generation_config": {"temperature": 0.0, "response_mime_type": "application/json"}}}))
    path = work / "gemini_batch_input.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    up = client.files.upload(file=str(path), config=types.UploadFileConfig(display_name=path.stem, mime_type="jsonl"))
    job = client.batches.create(model=models.pop(), src=up.name, config={"display_name": f"batch-{int(time.time())}"})
    return {"provider": "gemini", "job": job.name, "n": len(items)}


def gemini_status(state: dict) -> str:
    from google import genai
    return genai.Client(api_key=_key("GEMINI_API_KEY")).batches.get(name=state["job"]).state.name


def gemini_results(state: dict, work: Path):
    from google import genai
    client = genai.Client(api_key=_key("GEMINI_API_KEY"))
    job = client.batches.get(name=state["job"])
    if job.state.name != "JOB_STATE_SUCCEEDED":
        raise SystemExit(f"batch is {job.state.name}, not JOB_STATE_SUCCEEDED")
    data = client.files.download(file=job.dest.file_name).decode("utf-8")
    (work / "gemini_batch_output.jsonl").write_text(data, encoding="utf-8")
    for line in data.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        resp = rec.get("response")
        if not resp:
            yield rec.get("key"), None, json.dumps(rec.get("error") or rec)[:500], 0, 0, 0
            continue
        parts = ((resp.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        raw = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        u = resp.get("usageMetadata") or resp.get("usage_metadata") or {}
        tin = u.get("promptTokenCount", u.get("prompt_token_count", 0))
        tout = u.get("candidatesTokenCount", u.get("candidates_token_count", 0)) + u.get("thoughtsTokenCount", u.get("thoughts_token_count", 0))
        cached = u.get("cachedContentTokenCount", u.get("cached_content_token_count", 0))
        yield rec.get("key"), _parse(raw), raw, tin, tout, cached


def _claude(name):
    def run(*args):
        import claude_provider  # Anthropic SDK calls live there, not in this dispatcher
        return getattr(claude_provider, name)(*args)
    return run


PROVIDERS = {"groq": (groq_submit, groq_status, groq_results),
             "gemini": (gemini_submit, gemini_status, gemini_results),
             "claude": (_claude("claude_submit"), _claude("claude_status"), _claude("claude_results"))}


def collect(results, state: dict, cache_dir: Path, log: Path | None, price: tuple[float, float]) -> None:
    """Write valid JSON results into the Runner cache; leave failures uncached so a live
    run retries them. Field-level validation still happens in the pipeline."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ok = bad = 0
    for key, obj, raw, tin, tout, cached, *exact in results:
        if log:
            usd = exact[0] if exact else tin / 1e6 * price[0] + tout / 1e6 * price[1]
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mode": "batch", "job": state["job"],
                                    "model": state.get("model", ""), "in": tin, "out": tout, "cached_in": cached,
                                    "usd": round(usd, 6)}) + "\n")
        if obj is None:
            bad += 1
            print(f"  not cached {str(key)[:12]}: {raw[:160]!r}")
            continue
        (cache_dir / f"{key}.json").write_text(json.dumps(
            {"ok": True, "output": obj, "problems": [], "raw": None, "model": state.get("model", ""),
             "key": key, "via": "batch"}, ensure_ascii=False, indent=1), encoding="utf-8")
        ok += 1
    print(f"cached {ok}, left for live retry {bad}, of {state['n']} submitted")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("provider", choices=PROVIDERS)
    ap.add_argument("action", choices=["submit", "status", "collect"])
    ap.add_argument("requests", nargs="?")
    ap.add_argument("--state", required=True)
    ap.add_argument("--window", default="24h")
    ap.add_argument("--cache-dir", default="cache/llm")
    ap.add_argument("--log", default="")
    ap.add_argument("--price-in", type=float, default=0.0)
    ap.add_argument("--price-out", type=float, default=0.0)
    a = ap.parse_args()
    load_dotenv()
    submit, status, results = PROVIDERS[a.provider]
    state_path, work = Path(a.state), Path(a.state).parent
    if a.action == "submit":
        items = load_requests(a.requests)
        state = submit(items, work, a.window)
        state["model"] = items[0]["model"] if len({r["model"] for r in items}) == 1 else "mixed"
        state_path.write_text(json.dumps(state, indent=1), encoding="utf-8")
        print(f"submitted {state['n']} -> job {state['job']} (state in {state_path})")
    else:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if a.action == "status":
            print(status(state))
        else:
            collect(results(state, work), state, Path(a.cache_dir), Path(a.log) if a.log else None, (a.price_in, a.price_out))


if __name__ == "__main__":
    main()
