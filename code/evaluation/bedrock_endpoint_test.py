"""Live smoke test for the AWS Bedrock endpoint the message extractor calls.

Makes at most three real calls, each one step further along the path to a usable
extraction, so a failure names the layer that broke:

    T1 config   key, model id and endpoint are present        (no network)
    T2 models   GET /models - can the key reach the endpoint?  (informational)
    T3 chat     plain completion round trip                   (auth + model access)
    T4 schema   one real message through bedrock_json + the strict schema and
                the same validator run_extract uses            (extraction works)

    python code/evaluation/bedrock_endpoint_test.py

Calls are NOT written to cache/llm_calls.jsonl, so this never pollutes the usage
report. The key is never printed.
"""
from __future__ import annotations

import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import io_layer  # noqa: E402
from extract import llm  # noqa: E402  (importing it loads the repo-root .env)
from extract.contract import RESPONSE_SCHEMA  # noqa: E402
from extract.prompts import MESSAGE_SYSTEM  # noqa: E402
from extract.run_extract import _render_batch, _validate_batch  # noqa: E402

PASS, FAIL = [], []


def report(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<34} {detail}")


def main() -> None:
    env = os.environ
    key = env.get("AWS_BEARER_TOKEN_BEDROCK", "").strip()
    model = env.get("BEDROCK_MODEL_ID", "").strip()
    base = llm.bedrock_base_url()
    print(f"endpoint: {base}\nmodel:    {model or '(unset)'}\n")

    report("T1 AWS_BEARER_TOKEN_BEDROCK set", bool(key), f"({len(key)} chars)" if key else
           "-> add it to .env at the repo root")
    report("T1 BEDROCK_MODEL_ID set", bool(model), model or "-> add it to .env")
    if FAIL:
        return finish()

    from openai import OpenAI
    client = OpenAI(api_key=key, base_url=base, max_retries=0, timeout=60)

    # T2 is informational: not every Bedrock endpoint serves /models.
    try:
        ids = sorted(m.id for m in client.models.list())
        print(f"  INFO  T2 /models lists {len(ids)} models; "
              f"configured model {'IS' if model in ids else 'is NOT'} among them")
        if model not in ids:
            for mid in [i for i in ids if "gpt" in i.lower() or "openai" in i.lower()][:15]:
                print(f"          {mid}")
    except Exception as exc:
        print(f"  INFO  T2 /models unavailable: {type(exc).__name__}: {exc}"[:400])

    try:
        resp = client.chat.completions.create(
            model=model, temperature=0.0,
            messages=[{"role": "user", "content": "Reply with exactly the word: pong"}])
        text = (resp.choices[0].message.content or "").strip()
        report("T3 chat round trip", bool(text),
               f"reply={text[:40]!r} tokens={resp.usage.prompt_tokens}+{resp.usage.completion_tokens}")
    except Exception as exc:
        report("T3 chat round trip", False, f"{type(exc).__name__}: {exc}"[:800])
        return finish()

    rows = list(io_layer.load().messages.itertuples())[:2]
    budget = llm.Budget(max_calls=1, command="bedrock_endpoint_test")
    try:
        parsed, rec = llm.bedrock_json(MESSAGE_SYSTEM, _render_batch(rows), RESPONSE_SCHEMA,
                                       "bedrock_endpoint_test", budget, model=model)
        evidence = _validate_batch(parsed, rows, model)
        report("T4 strict-schema extraction", True,
               f"{rec.latency_s:.1f}s {rec.input_tokens}+{rec.output_tokens} tok")
        for ev in evidence:
            print(f"          {ev.source_id}: {ev.intent} {ev.currency} {ev.amount}")
    except Exception as exc:
        report("T4 strict-schema extraction", False, f"{type(exc).__name__}: {exc}"[:800])

    finish()


def finish() -> None:
    print(f"\n{'=' * 70}\npassed {len(PASS)}   failed {len(FAIL)}")
    if FAIL:
        print("FAILED:", ", ".join(FAIL))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
