"""Provider adapters for llm_cache.Runner: Groq (default for text), Gemini (images/PDFs), Bedrock.

    from providers import groq_call, gemini_call, bedrock_call, Ladder
    runner = Runner(call=groq_call, ...)                       # text extraction
    runner = Runner(call=Ladder(gemini_call, ["gemini-3.8-flash", "gemini-3.1-flash-lite"]), ...)

Keys come from the environment (or a gitignored .env loaded by load_dotenv()):
GROQ_API_KEY, GEMINI_API_KEY, AWS_BEARER_TOKEN_BEDROCK (+ AWS_REGION).
Model ids change: run `python scripts/providers.py --list groq|gemini|bedrock`
before choosing, and compare candidates on the labelled rows before committing.

Lessons baked in (from real runs):
  * Groq: json_schema + strict works on openai/gpt-oss-*; batch several short items
    per call to stay under daily token caps; free/dev tiers cap tokens per day.
  * Gemini: free-tier quotas are per model per day (429 RESOURCE_EXHAUSTED). Ladder
    retires an exhausted/missing model and steps to the next instead of failing.
    Thinking tokens are billed as output: count them.
  * Bedrock (OpenAI-compatible endpoint): calls can hang -> short timeout, no SDK
    retries; constrained decoding corrupted decimals in "number" fields -> ask for
    numbers as strings and parse in code; many listed models are access-denied
    per account -> probe with one tiny call first.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

def load_dotenv(path: str | Path = ".env") -> None:
    """KEY=VALUE lines into os.environ; exported variables win; never prints values."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        value = value.strip()
        value = value[1:].split(value[0], 1)[0] if value[:1] in "'\"" else re.split(r"\s+#", " " + value, 1)[0].strip()
        if value:
            os.environ.setdefault(name.strip(), value)


def _key(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is not set (export it or put it in a gitignored .env)")
    return value


def _parse(text: str) -> dict | None:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _result(obj, raw, tin, tout, cached=0) -> dict:
    return {"obj": obj, "raw": raw, "in": tin or 0, "out": tout or 0, "cached": cached or 0}


# --- OpenAI-compatible chat (Groq, Bedrock) ---------------------------------------

def _chat(client, model, system, user, schema, attachments) -> dict:
    if attachments:
        raise ValueError("this adapter is text-only here; send images/PDFs to gemini_call")
    kwargs = {"model": model, "temperature": 0.0,
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if schema:
        kwargs["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": "record", "schema": schema, "strict": True}}
    else:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    raw = resp.choices[0].message.content or ""
    details = getattr(resp.usage, "prompt_tokens_details", None)
    return _result(_parse(raw), raw, resp.usage.prompt_tokens, resp.usage.completion_tokens,
                   getattr(details, "cached_tokens", 0) if details else 0)


def groq_call(model, system, user, schema=None, attachments=None) -> dict:
    from groq import Groq  # pip install groq
    return _chat(Groq(api_key=_key("GROQ_API_KEY")), model, system, user, schema, attachments)


def numbers_as_strings(schema):
    """Bedrock workaround: request numeric fields as strings; parse them in your validator."""
    if isinstance(schema, list):
        return [numbers_as_strings(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: numbers_as_strings(v) for k, v in schema.items()}
    t = out.get("type")
    if t == "number":
        out["type"] = "string"
    elif isinstance(t, list):
        out["type"] = ["string" if x == "number" else x for x in t]
    return out


def bedrock_call(model, system, user, schema=None, attachments=None) -> dict:
    from openai import OpenAI  # pip install openai
    region = os.environ.get("AWS_REGION", "us-east-1")
    base = os.environ.get("BEDROCK_BASE_URL") or f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"
    client = OpenAI(api_key=_key("AWS_BEARER_TOKEN_BEDROCK"), base_url=base, timeout=120.0, max_retries=0)
    return _chat(client, model, system, user, numbers_as_strings(schema) if schema else None, attachments)


# --- Gemini (text, images, PDFs) ----------------------------------------------------

def gemini_call(model, system, user, schema=None, attachments=None) -> dict:
    """attachments: list of (bytes, mime_type), e.g. (png_bytes, "image/png"), (pdf, "application/pdf").
    The schema is stated in the prompt and enforced by your validator (the tested path)."""
    from google import genai  # pip install google-genai
    from google.genai import types
    client = genai.Client(api_key=_key("GEMINI_API_KEY"))
    prompt = user if not schema else f"{user}\n\nReturn JSON matching this schema:\n{json.dumps(schema)}"
    parts = [types.Part.from_bytes(data=b, mime_type=m) for b, m in (attachments or [])] + [prompt]
    resp = client.models.generate_content(
        model=model, contents=parts,
        config=types.GenerateContentConfig(system_instruction=system, temperature=0.0,
                                           response_mime_type="application/json"))
    u = resp.usage_metadata
    out = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
    return _result(_parse(resp.text), resp.text, getattr(u, "prompt_token_count", 0), out,
                   getattr(u, "cached_content_token_count", 0))


# --- model ladder ---------------------------------------------------------------

RETIRE = ("RESOURCE_EXHAUSTED", "429", "NOT_FOUND", "404", "UNAVAILABLE", "503", "AccessDenied", "403")


class Ladder:
    """Wraps an adapter; on quota/missing-model errors retires that model and tries the next.
    The model actually used is returned in result["model"] so the usage report can name it.
    Note: the Runner caches under the FIRST model id it was asked for; keep the ladder fixed per run."""

    def __init__(self, adapter, models: list[str]):
        self.adapter, self.models, self.retired = adapter, list(models), set()

    def __call__(self, _model, system, user, schema=None, attachments=None) -> dict:
        errors = []
        for m in [x for x in self.models if x not in self.retired]:
            try:
                res = self.adapter(m, system, user, schema, attachments)
                res["model"] = m
                return res
            except Exception as exc:
                if any(code in str(exc) for code in RETIRE):
                    self.retired.add(m)
                    errors.append(f"{m}: {str(exc)[:200]}")
                    continue
                raise
        raise RuntimeError("every model in the ladder is retired: " + " | ".join(errors))


def list_models(provider: str) -> list[str]:
    if provider == "groq":
        from groq import Groq
        return sorted(m.id for m in Groq(api_key=_key("GROQ_API_KEY")).models.list().data)
    if provider == "gemini":
        from google import genai
        return sorted(m.name for m in genai.Client(api_key=_key("GEMINI_API_KEY")).models.list())
    if provider == "bedrock":
        from openai import OpenAI
        region = os.environ.get("AWS_REGION", "us-east-1")
        base = os.environ.get("BEDROCK_BASE_URL") or f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"
        return sorted(m.id for m in OpenAI(api_key=_key("AWS_BEARER_TOKEN_BEDROCK"), base_url=base).models.list().data)
    raise SystemExit("provider must be groq, gemini or bedrock")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--list":
        load_dotenv()
        print("\n".join(list_models(sys.argv[2])))
    else:
        print(__doc__)
