"""Phase 3 runner: turn the corpus into cached evidence, offline from scoring.

    python -m extract.run_extract messages    # 215 messages -> cache/evidence.jsonl
    python -m extract.run_extract images      #  16 images   -> cache/evidence.jsonl

main.py never calls a provider. It reads the caches these commands write, so the
scored run cannot fail because a provider is down, throttled, or slow.

Degradation is per message, not per corpus. A batch the model fails on twice
falls back to the regex stub for those messages only, tagged so usage.py can
report exactly how many rows the model actually produced.
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import io_layer  # noqa: E402

from . import cache as EC  # noqa: E402
from . import llm  # noqa: E402
from .contract import CURRENCIES, PROMPT_VERSION, RESPONSE_SCHEMA, Evidence  # noqa: E402
from .llm import (GEMINI_LADDER, Budget, BudgetExceeded,  # noqa: E402
                  gemini_json, message_llm, should_retire_model)
from .prompts import IMAGE_SYSTEM, MESSAGE_SYSTEM  # noqa: E402
from .stub import extract as stub_extract  # noqa: E402

BATCH_SIZE = 10          # 215 messages -> 22 calls; amortises a ~1k-token prompt
MESSAGE_PAUSE_S = 2.0    # stay well inside the free-tier requests-per-minute cap
GEMINI_PAUSE_S = 5.0

# The intents that carry a confirmed salary figure. The deterministic
# validator compares the model against the regex extractor on exactly these.
SALARY_INTENTS = ("salary_increase", "first_salary", "salary_resumes")
IMAGE_DIR = io_layer.DATASET / "media" / "images"

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NUMBER_IN_TEXT = re.compile(r"\d[\d,]*(?:\.\d+)?")
_ISO_IN_TEXT = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_DMY_IN_TEXT = re.compile(r"\b(\d{1,2}) ([A-Z][a-z]+) (\d{4})\b")   # "24 July 2026"


# --- validation: nothing malformed reaches the engine ------------------------

def _number(value, label: str) -> float | None:
    """Strict, but not brittle about JSON's missing number type.

    Strict json_schema decoding guarantees a real number, so this should never
    fire on the message path. Gemini gets JSON mode rather than a schema (its schema
    dialect has no nullable-enum form), and the lite models answer "704.05" or
    "79,679.26" as often as 704.05. Parsing a well-formed numeric string is
    lossless; anything else still raises, because coercing a malformed answer to
    a default is how a pipeline produces confident garbage.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a number or null, got {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "").strip())
        except ValueError:
            pass
    raise ValueError(f"{label} must be a number or null, got {value!r}")


def _dates_in(text: str) -> set[str]:
    found = set(_ISO_IN_TEXT.findall(text))
    for day, month, year in _DMY_IN_TEXT.findall(text):
        try:
            found.add(datetime.strptime(f"{day} {month} {year}", "%d %B %Y").strftime("%Y-%m-%d"))
        except ValueError:
            pass
    return found


def _ungrounded(item: dict, text: str) -> list[str]:
    """Slots whose value is not written in the message. Empty list = grounded.

    Rule 1 of the prompt ("never infer a value the message does not state") made
    mechanical. Six Bedrock models broke it in three ways on this corpus:
    decimals corrupted by constrained decoding (EUR 1346.40 -> 134640), dates
    invented for "from the next payment", and a currency filled in for messages
    that name none. The shipped gpt-oss-20b cache passes on all 215 records.
    """
    numbers = {float(n.replace(",", "")) for n in _NUMBER_IN_TEXT.findall(text)}
    bad = []
    for slot in ("amount", "secondary_amount", "percent_change"):
        value = item.get(slot)
        if value is None:
            continue
        try:
            if float(str(value).replace(",", "")) in numbers:
                continue
        except ValueError:
            pass   # malformed numbers are _validate_item's to report
        bad.append(slot)
    if item.get("currency") is not None and str(item["currency"]) not in text:
        bad.append("currency")
    if item.get("effective_date") is not None and str(item["effective_date"]) not in _dates_in(text):
        bad.append("effective_date")
    return bad


def _validate_item(item: dict, message_id: str, user_id: str, model: str) -> Evidence:
    """Build an Evidence or raise with a message precise enough to retry on."""
    if not isinstance(item, dict):
        raise ValueError(f"expected an object per result, got {type(item).__name__}")
    got = item.get("source_id")
    if got != message_id:
        raise ValueError(f"source_id mismatch: expected {message_id!r}, got {got!r}")
    currency = item.get("currency")
    if currency is not None and currency not in CURRENCIES:
        raise ValueError(f"{message_id}: currency must be one of {CURRENCIES} or null")
    effective = item.get("effective_date")
    if effective is not None and not _DATE.match(str(effective)):
        raise ValueError(f"{message_id}: effective_date must be YYYY-MM-DD or null")
    # Evidence.__post_init__ rejects an unknown intent; that is the closed enum.
    return Evidence(
        source_id=message_id,
        user_id=user_id,
        intent=str(item.get("intent")),
        amount=_number(item.get("amount"), f"{message_id}.amount"),
        currency=currency,
        effective_date=effective,
        secondary_amount=_number(item.get("secondary_amount"), f"{message_id}.secondary"),
        percent_change=_number(item.get("percent_change"), f"{message_id}.percent"),
        confidence=_number(item.get("confidence"), f"{message_id}.confidence") or 0.0,
        raw={"extractor": "llm", "model": model},
    )


def _sanity_check_extraction(ev: Evidence, message_text: str) -> Evidence:
    """Deterministic validator: don't let the LLM discard obvious financial facts.

    If the LLM answers insufficient_information or misses an explicit salary figure
    when the text contains confirmed salary evidence, fall back to the deterministic
    extractor so a prompt hallucination cannot silently zero out real income.
    """
    # The guard used to trigger only on insufficient_information, or on a salary
    # intent with a null amount. The failure it was built for was neither: the
    # model read "Gaji pokok yang dikonfirmasi adalah IDR 38760000. Komisi ...
    # belum disetujui" and answered commission_pending, letting the secondary
    # unapproved-commission clause bury a confirmed base salary. That walked
    # straight through the old condition.
    #
    # The trigger is now the disagreement itself: fire whenever the deterministic
    # extractor finds a salary figure that the model's answer does not carry.
    if ev.intent in SALARY_INTENTS and ev.amount is not None:
        return ev  # the model already captured a salary amount; leave it alone
    stub_ev = stub_extract(ev.source_id, ev.user_id, message_text)
    if stub_ev.intent in SALARY_INTENTS and stub_ev.amount is not None:
        stub_ev.related_event_id = ev.related_event_id
        stub_ev.raw = {"extractor": "deterministic_validator", "model": ev.raw.get("model"),
                       "overrode": ev.intent}
        return stub_ev
    return ev


def _validate_batch(parsed: dict, batch: list, model: str) -> list[Evidence]:
    results = parsed.get("results")
    if not isinstance(results, list):
        raise ValueError("top-level 'results' must be a list")
    if len(results) != len(batch):
        raise ValueError(f"expected {len(batch)} results, got {len(results)}")
    ungrounded = [f"{row.message_id}: {', '.join(f'{slot}={item.get(slot)!r}' for slot in bad)}"
                  for item, row in zip(results, batch)
                  if isinstance(item, dict) and (bad := _ungrounded(item, str(row.message_text)))]
    if ungrounded:
        raise ValueError("values not written in the message - copy them exactly or use null: "
                         + "; ".join(ungrounded))
    return [_sanity_check_extraction(_validate_item(item, row.message_id, row.user_id, model),
                                     row.message_text)
            for item, row in zip(results, batch)]


def _render_batch(batch: list) -> str:
    lines = []
    for n, row in enumerate(batch, 1):
        text = " ".join(str(row.message_text).split())
        lines.append(f"{n}. source_id={row.message_id}\n{text}")
    return "\n\n".join(lines)


# --- messages -----------------------------------------------------------------

def _save(records: list[Evidence], fallbacks: int, provider: str, model: str) -> None:
    """Written after EVERY batch, not once at the end: a rate limit or a spent
    budget must leave the finished work on disk, not throw it away."""
    EC.save_messages(records, meta={
        "provider": provider, "model": model, "prompt_version": PROMPT_VERSION,
        "batch_size": BATCH_SIZE, "messages": len(records),
        "extracted_by_model": sum(1 for e in records if e.raw.get("extractor") == "llm"),
        "stub_fallbacks": fallbacks,
    })


def run_messages(budget: Budget, limit: int | None = None) -> list[Evidence]:
    provider, model, call = message_llm()
    print(f"message extraction: {provider} / {model}")
    data = io_layer.load()
    rows = list(data.messages.itertuples())[:limit]

    done: dict[str, Evidence] = {}
    for evs in EC.load_messages().values():
        for ev in evs:
            if ev.raw.get("extractor") == "llm":
                done[ev.source_id] = ev
    if done:
        print(f"resuming: {len(done)} messages already extracted by the model")

    out = [done[r.message_id] for r in rows if r.message_id in done]
    pending = [r for r in rows if r.message_id not in done]
    fallbacks = 0

    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start:start + BATCH_SIZE]
        budget.check()
        user_msg = _render_batch(batch)
        purpose = f"messages[{batch[0].message_id}..{batch[-1].message_id}]"
        evidence, problem = None, ""
        for attempt in (1, 2):
            try:
                prompt = user_msg if attempt == 1 else (
                    f"{user_msg}\n\nYour previous answer was REJECTED: {problem}\n"
                    f"Return a corrected JSON object with exactly {len(batch)} results.")
                parsed, _ = call(MESSAGE_SYSTEM, prompt, RESPONSE_SCHEMA, purpose, budget, model=model)
                evidence = _validate_batch(parsed, batch, model)
                break
            except BudgetExceeded:
                raise
            except Exception as exc:
                problem = f"{type(exc).__name__}: {exc}"[:200]
                print(f"  {purpose} attempt {attempt} failed: {problem}")
                time.sleep(MESSAGE_PAUSE_S)

        if evidence is None:
            # Loud, per-message degradation - never a silent default.
            fallbacks += len(batch)
            print(f"  {purpose}: falling back to the regex stub for {len(batch)} messages")
            evidence = []
            for row in batch:
                ev = stub_extract(row.message_id, row.user_id, row.message_text)
                ev.raw = {"extractor": "stub_fallback", "error": problem}
                evidence.append(ev)

        out.extend(evidence)
        _save(out, fallbacks, provider, model)
        # Flush the call log on the same beat as the cache. An interrupted run
        # already keeps its finished records (that is what _save is for), but
        # until this line its TOKENS died with the process, so usage_report.md
        # under-reported what the run actually spent. Both artifacts now advance
        # together, and neither can get ahead of the other.
        budget.flush()
        print(f"  {purpose}: {len(out)}/{len(rows)} done  "
              f"({budget.tokens:,} tok, ${budget.cost_usd:.4f})")
        time.sleep(MESSAGE_PAUSE_S)

    _save(out, fallbacks, provider, model)
    by_model = sum(1 for e in out if e.raw.get("extractor") == "llm")
    print(f"\nwrote {len(out)} records -> {EC.LEDGER_FILE}"
          f"  (model {by_model}, stub fallback {fallbacks})")
    return out


# --- images -------------------------------------------------------------------

def run_images(budget: Budget, limit: int | None = None) -> dict:
    data = io_layer.load()
    events = data.events.set_index("event_id")
    rows = list(data.images.itertuples())[:limit]

    out = EC.load_image_readings()
    exhausted: set[str] = set()
    if out:
        print(f"resuming: {len(out)} images already read")

    for row in rows:
        event_id = row.related_event_id
        if event_id in out:
            continue
        budget.check()
        path = IMAGE_DIR / f"{row.image_id}.png"
        if not path.exists():
            # The spec is explicit: do not invent evidence when a file is absent.
            print(f"  {row.image_id}: no file at {path}; skipped")
            continue
        event = events.loc[event_id]
        home = data.profile(row.user_id).home_currency
        prompt = (f"Event description: {event.description}\n"
                  f"Category: {event.category}   Direction: {event.direction}\n"
                  f"Settlement date: {event.settlement_date.date()}\n"
                  f"The user's home currency is {home}, but the document may be in "
                  f"another currency - report what the document shows.")
        for model in GEMINI_LADDER:
            if model in exhausted:
                continue
            try:
                parsed, rec = gemini_json(IMAGE_SYSTEM, prompt, path,
                                          f"image[{row.image_id}]", budget, model=model)
                amount = _number(parsed.get("amount"), f"{row.image_id}.amount")
                currency = parsed.get("currency")
                if currency is not None and currency not in CURRENCIES:
                    raise ValueError(f"currency {currency!r} outside {CURRENCIES}")
                out[event_id] = {
                    "amount": amount, "currency": currency,
                    "field": parsed.get("field"),
                    "confidence": _number(parsed.get("confidence"), "confidence") or 0.0,
                    "source": model, "image_id": row.image_id,
                    "latency_s": round(rec.latency_s, 2),
                }
                print(f"  {row.image_id} -> {event_id}: {currency} {amount} "
                      f"[{parsed.get('field')}]  ({model})")
                break
            except BudgetExceeded:
                raise
            except Exception as exc:
                if should_retire_model(exc):
                    # Retiring it for the rest of the run stops the other fifteen
                    # images each paying for the identical failure.
                    exhausted.add(model)
                    print(f"  {model}: unusable ({type(exc).__name__}); "
                          f"stepping to the next model")
                    continue
                print(f"  {row.image_id}: FAILED {type(exc).__name__}: {exc}"[:200])
                break
        else:
            print(f"  {row.image_id}: every model in the ladder is out of quota")
        EC.save_image_readings(out)
        time.sleep(GEMINI_PAUSE_S)

    print(f"\nwrote {len(out)} readings -> {EC.LEDGER_FILE}")
    return out


def main(argv: list[str]) -> int:
    what = argv[1] if len(argv) > 1 else "all"
    limit = int(argv[2]) if len(argv) > 2 else None
    budget = Budget()
    try:
        if what in ("messages", "all"):
            budget.command = "messages"
            run_messages(budget, limit)
            budget.flush()
        if what in ("images", "all"):
            budget.command = "images"
            run_images(budget, limit)
    except BudgetExceeded as exc:
        print(f"\nSTOPPED: {exc}\nRe-run to resume; finished work is cached.")
        return 2
    finally:
        budget.flush()
        print(f"\n{budget.calls} calls | {budget.tokens:,} tokens | "
              f"${budget.cost_usd:.4f} | log -> {llm.CALL_LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
