"""Claude (Anthropic API) adapter for llm_cache.Runner, plus Message Batches for batch.py.

    from claude_provider import claude_call
    runner = Runner(call=claude_call, ...)
    runner.run(model="claude-opus-5-5", system=SYSTEM, user=ITEM, schema=SCHEMA,
               attachments=[(png_bytes, "image/png"), (pdf_bytes, "application/pdf")])

Credentials: the SDK resolves ANTHROPIC_API_KEY (or an `ant auth login` profile) itself.
pip install anthropic

Model (verified 2026-10-24; check the Models API before a challenge):
  claude-opus-5-5   $4 / $20 per 1M in/out, cache reads $0.20   <- default
  claude-sonnet-5-5 $2 / $10,               cache reads $0.20
  claude-haiku-5-5  $0.10 / $0.50 (prompts up to 100K tokens)
Compare on the labelled rows before choosing; the cheaper models are your call, not a default.

What the adapter does, and why:
  * Structured JSON via output_config.format (json_schema); the schema must set
    additionalProperties: false and list every key in required.
  * Prompt caching: an explicit cache_control breakpoint on the STATIC system block, so
    every item reads the shared prefix. (Top-level automatic caching would put the
    breakpoint after each item's unique text: a write premium that is never read back.)
    The prefix must be at least 512 tokens on the 5.5 models or it silently won't cache;
    check cached tokens in the call log. Writes cost 1.25x input (5-minute TTL), reads 0.05x
    on Opus 5.5 / 0.1x elsewhere.
  * Thinking is always on for Opus 5.5 and counts toward max_tokens; effort is the dial
    (TOOLKIT_CLAUDE_EFFORT, default "medium" = the model default). Raise it only if measured accuracy
    on the labelled rows improves. Sampling parameters (temperature etc.) are rejected by the
    API, so determinism comes from the local response cache.
  * stop_reason "refusal" is returned as an invalid result, never parsed. Live calls opt into
    server-side refusal fallbacks ("default" routing); the Batches API rejects that field, so
    batch requests go without it.
"""
from __future__ import annotations

import base64
import json
import os

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
CACHE_TTL = os.environ.get("TOOLKIT_CLAUDE_CACHE_TTL", "")          # "" = 5 minutes, or "1h"
MAX_TOKENS = int(os.environ.get("TOOLKIT_CLAUDE_MAX_TOKENS", "16000"))

# USD per 1M tokens: input, output, cache read. Cache writes = 1.25x input (5m) or 2x (1h).
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}


def build_params(model: str, system: str, user: str, schema: dict | None, attachments) -> dict:
    """One request body shared by live calls and batch requests (same bytes -> same cache prefix)."""
    marker = {"type": "ephemeral", **({"ttl": CACHE_TTL} if CACHE_TTL else {})}
    blocks = []
    for data, mime in attachments or []:
        kind = "document" if mime == "application/pdf" else "image"
        blocks.append({"type": kind, "source": {"type": "base64", "media_type": mime,
                                                "data": base64.standard_b64encode(data).decode("utf-8")}})
    blocks.append({"type": "text", "text": user})
    params = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": [{"type": "text", "text": system, "cache_control": marker}],
        "messages": [{"role": "user", "content": blocks}],
        "output_config": {"effort": os.environ.get("TOOLKIT_CLAUDE_EFFORT", "medium")},
    }
    if schema:
        params["output_config"]["format"] = {"type": "json_schema", "schema": schema}
    return params


def usage_cost(model: str, usage, batch: bool = False) -> dict:
    """Token counts and USD from a Messages usage object (or its dict form)."""
    get = (lambda k: usage.get(k) or 0) if isinstance(usage, dict) else (lambda k: getattr(usage, k, 0) or 0)
    fresh, read, write, out = (get("input_tokens"), get("cache_read_input_tokens"),
                               get("cache_creation_input_tokens"), get("output_tokens"))
    p_in, p_out, p_read = PRICES.get(model, (0.0, 0.0, 0.0))
    write_rate = p_in * (2.0 if CACHE_TTL == "1h" else 1.25)
    usd = (fresh * p_in + write * write_rate + read * p_read + out * p_out) / 1e6
    return {"in": fresh + read + write, "out": out, "cached": read, "usd": usd * (0.5 if batch else 1.0)}


def read_message(model: str, message, batch: bool = False) -> dict:
    """Message -> the Runner's result dict. Refusals and truncation come back unparsed."""
    cost = usage_cost(model, message.usage, batch)
    if message.stop_reason == "refusal":
        details = getattr(message, "stop_details", None)
        return {"obj": None, "raw": f"refusal: {getattr(details, 'category', None)}", **cost}
    text = next((b.text for b in message.content if b.type == "text"), "")
    if message.stop_reason == "max_tokens":
        return {"obj": None, "raw": "max_tokens reached before the JSON finished: " + text[:200], **cost}
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        obj = None
    return {"obj": obj, "raw": text, **cost}


def claude_call(model, system, user, schema=None, attachments=None) -> dict:
    import anthropic
    client = anthropic.Anthropic()
    message = client.beta.messages.create(
        **build_params(model, system, user, schema, attachments),
        betas=[FALLBACK_BETA],
        extra_body={"fallbacks": "default"},  # field newer than this SDK's typings
    )
    res = read_message(model, message)
    res["model"] = getattr(message, "model", model)  # the model that actually answered
    return res


# --- Message Batches (used by batch.py: python scripts/batch.py claude submit ...) --------

def claude_submit(items: list[dict], work, window: str) -> dict:
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = anthropic.Anthropic()
    requests = [Request(custom_id=r["_key"],  # sha256 hex: 64 chars of [0-9a-f]
                        params=MessageCreateParamsNonStreaming(
                            **build_params(r["model"], r["system"], r["user"], r.get("schema"), r["_att"])))
                for r in items]
    batch = client.messages.batches.create(requests=requests)
    return {"provider": "claude", "job": batch.id, "n": len(items)}


def claude_status(state: dict) -> str:
    import anthropic
    b = anthropic.Anthropic().messages.batches.retrieve(state["job"])
    c = b.request_counts
    return f"{b.processing_status} (processing {c.processing}, succeeded {c.succeeded}, errored {c.errored}, expired {c.expired})"


def claude_results(state: dict, work):
    import anthropic
    client = anthropic.Anthropic()
    if client.messages.batches.retrieve(state["job"]).processing_status != "ended":
        raise SystemExit("batch has not ended yet")
    for item in client.messages.batches.results(state["job"]):  # any order: keyed by custom_id
        if item.result.type != "succeeded":
            error = getattr(item.result, "error", None)
            yield item.custom_id, None, f"{item.result.type}: {getattr(error, 'type', '')}", 0, 0, 0, 0.0
            continue
        msg = item.result.message
        res = read_message(msg.model, msg, batch=True)
        yield item.custom_id, res["obj"], res["raw"], res["in"], res["out"], res["cached"], res["usd"]
