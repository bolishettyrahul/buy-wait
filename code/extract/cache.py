"""Evidence cache: the seam that keeps model failure out of the final run.

Extraction is a separate step that writes cache/evidence.jsonl. main.py only ever
READS that ledger, so the scoring run makes zero API calls and cannot fail because
a provider is down, throttled, or slow.

The ledger holds BOTH evidence streams in one shape - 215 message rows and 16
image rows, one JSON object per line, behind a {"kind": "meta"} header. Messages
and images answer different questions but produce the same kind of fact (a typed
claim about one user's cash), and one line-addressable file is far easier to diff,
grep and audit than two files with two different shapes.

Degradation is layered, every layer is explicit rather than silent, and the ladder
is applied PER SOURCE rather than per corpus:
  1. cached LLM extraction        (gemini/groq, written by run_extract.py)
  2. deterministic regex stub     (messages - covers 214/215 templates)
  3. hand-verified image cache    (images - covers all 16 documents)
  4. peer-median imputation       (images - available, not currently wired)
Never a silent zero: the spec forbids treating a blank amount as zero.

Use evidence_for() and load_image_amounts(); neither load_messages() nor a bare
file read applies the ladder.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .contract import PROMPT_VERSION, Evidence
from .stub import extract as stub_extract

CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "cache"

# One ledger for BOTH evidence streams. Messages and images answer different
# questions but produce the same kind of fact - a typed claim about one user's
# cash - so they belong in one append-friendly, line-addressable record rather
# than two files with two shapes. Line 1 is a {"kind": "meta"} header; every other
# line is one extracted source, tagged kind="message" or kind="image".
LEDGER_FILE = CACHE_DIR / "evidence.jsonl"

# Rung 3 of the ladder: a hand-checked reading of all 16 documents, kept as the
# fallback for any image the model did not return and as image_eval.py's ground
# truth. It is an INPUT - nothing in this module ever writes it.
IMAGE_FILE = CACHE_DIR / "image_amounts.json"


def cache_key(provider: str, model: str, source_id: str, payload: str) -> str:
    """Bumping PROMPT_VERSION invalidates cleanly; editing a source re-extracts."""
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    raw = f"{provider}|{model}|{PROMPT_VERSION}|{source_id}|{digest}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def read_ledger(kind: str | None = None) -> list[dict]:
    """Raw ledger lines, optionally filtered to one kind. Header line excluded."""
    if not LEDGER_FILE.exists():
        return []
    rows = []
    for line in LEDGER_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") == "meta":
            continue
        if kind is None or row.get("kind") == kind:
            rows.append(row)
    return rows


def write_ledger(rows: list[dict], meta: dict) -> None:
    """Rewrite the whole ledger: header line, then one line per source.

    Rewritten rather than appended so the file always describes exactly one state
    of the caches; the append-only history lives in llm_calls.jsonl.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"kind": "meta", **meta})]
    lines += [json.dumps(r) for r in rows]
    LEDGER_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_messages() -> dict[str, list[Evidence]]:
    """-> {user_id: [Evidence]}; empty when no cache exists.

    """
    rows = read_ledger("message")
    out: dict[str, list[Evidence]] = {}
    for record in rows:
        try:
            ev = Evidence.from_json(record)
        except ValueError:
            continue  # unknown intent from a stale cache: ignore, do not crash
        out.setdefault(ev.user_id, []).append(ev)
    return out


def save_messages(records: list[Evidence], meta: dict) -> None:
    """Write the message half of the ledger, preserving the image half."""
    images = read_ledger("image")
    rows = [{"kind": "message", **e.to_json()} for e in records] + images
    write_ledger(rows, {**meta, "images": len(images)})


def _readings(path: Path) -> dict[str, dict]:
    """Readings keyed by event_id, minus the `_meta` block those files carry."""
    if not path.exists():
        return {}
    blob = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in blob.items() if not k.startswith("_")}


def load_image_amounts() -> dict[str, dict]:
    """Blank-amount readings, model first. -> {event_id: {"amount", "currency", ...}}

    Same ladder as evidence_for, one rung down: gemini-2.5-flash reads all 16
    documents, and the hand-verified cache covers any document the model did not
    return. evaluation/image_eval.py scores one against the other - they agree on
    16/16 currencies and 15/16 amounts, the exception being a receipt whose
    printed "Grand Total" is the rounded form of its own Total line.
    """
    out = _readings(IMAGE_FILE)        # hand-verified, covers all 16
    out.update(load_image_readings())  # model readings win where present
    return out


def load_image_readings() -> dict[str, dict]:
    """The MODEL's readings alone, keyed by event_id, for resuming and scoring.

    Deliberately not load_image_amounts(): a runner that saw the verified cache
    merged in would treat hand-checked documents as already read and never call
    the model on them.
    """
    return {r["related_event_id"]: {k: v for k, v in r.items()
                                    if k not in ("kind", "related_event_id")}
            for r in read_ledger("image") if r.get("related_event_id")}


def save_image_readings(amounts: dict[str, dict]) -> None:
    """Write the image half of the ledger, preserving the message half."""
    messages = read_ledger("message")
    rows = messages + [
        {"kind": "image", "related_event_id": event_id, **reading}
        for event_id, reading in amounts.items()
    ]
    write_ledger(rows, {"messages": len(messages), "images": len(amounts)})


def impute_blank_amount(events, event_id: str) -> tuple[float, str] | None:
    """Last-resort fallback when no image reading is available.

    Uses the user's own median for that category. Explicitly NOT zero, and
    flagged so the usage report can state how many rows relied on it.
    """
    row = events[events.event_id == event_id]
    if row.empty:
        return None
    row = row.iloc[0]
    peers = events[
        (events.user_id == row.user_id)
        & (events.category == row.category)
        & (events.direction == row.direction)
        & (events.amount.notna())
    ]
    if peers.empty:
        return None
    return float(peers.amount.median()), "imputed_peer_median"


def evidence_for(messages) -> dict[str, list[Evidence]]:
    """The degradation ladder, applied per message. -> {user_id: [Evidence]}

    A cached model record wins for its own message; every message the cache does
    not cover falls back to the regex stub. The earlier idiom repeated at nine
    call sites - `load_messages() or extract_all(...)` - was all-or-nothing, so a
    cache holding 10 of 215 records silently dropped the other 205. A run that
    stops on a rate limit leaves exactly that kind of partial cache behind.
    """
    cached = {ev.source_id: ev for evs in load_messages().values() for ev in evs}
    out: dict[str, list[Evidence]] = {}
    for row in messages.itertuples():
        ev = cached.get(row.message_id) or stub_extract(
            row.message_id, row.user_id, row.message_text)
        # related_event_id is DATASET truth, not a model inference: messages.csv
        # populates it only when the message describes one supplied event row. It
        # is stamped here rather than extracted so no model can hallucinate a link
        # (and so adding it needs no re-extraction). 39 of 215 messages carry one.
        link = getattr(row, "related_event_id", None)
        ev.related_event_id = None if link is None or pd.isna(link) else str(link)
        out.setdefault(ev.user_id, []).append(ev)
    return out
