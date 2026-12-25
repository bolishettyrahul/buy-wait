"""Grounding validator tests: every extracted value must be written in the message.

Cases are the real failures seen when six Bedrock models extracted the corpus
(2026-10-21): decimal corruption under constrained decoding, invented dates, and
currencies filled in for messages that name none. The shipped cache is the
negative control - it is correct, so all 215 of its records must pass.

    python code/evaluation/grounding_test.py
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import io_layer  # noqa: E402
from extract import cache as EC  # noqa: E402
from extract import llm  # noqa: E402
from extract.run_extract import _ungrounded  # noqa: E402

PASS, FAIL = [], []
TEXT = io_layer.load().messages.set_index("message_id").message_text


def item(sid: str, **slots) -> dict:
    base = {"source_id": sid, "intent": "insufficient_information", "amount": None,
            "currency": None, "effective_date": None, "secondary_amount": None,
            "percent_change": None, "confidence": 0.9}
    return {**base, **slots}


def check(name: str, got: list[str], want: list[str]) -> None:
    ok = sorted(got) == sorted(want)
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<58} got={got} want={want}")


def main() -> None:
    # Decimal corruption: EUR 1346.40 came back as 134640, 1750.32 as 1750.
    check("G1 100x amount rejected (message_171)",
          _ungrounded(item("message_171", amount=134640, currency="EUR"), TEXT["message_171"]), ["amount"])
    check("G2 truncated amount rejected (message_153)",
          _ungrounded(item("message_153", amount=1750, currency="EUR"), TEXT["message_153"]), ["amount"])
    check("G3 exact amount accepted (message_171)",
          _ungrounded(item("message_171", amount=1346.40, currency="EUR"), TEXT["message_171"]), [])
    check("G4 amount as a numeric string accepted",
          _ungrounded(item("message_171", amount="1346.40", currency="EUR"), TEXT["message_171"]), [])
    # Invented date: "applies from the next rent payment" names no date.
    check("G5 invented effective_date rejected (message_51)",
          _ungrounded(item("message_51", percent_change=12, effective_date="2025-05-15"),
                      TEXT["message_51"]), ["effective_date"])
    check("G6 percent written in text accepted (message_51)",
          _ungrounded(item("message_51", percent_change=12), TEXT["message_51"]), [])
    # Month-name dates are as grounded as ISO ones: "received on 24 July 2026".
    check("G7 month-name date accepted (message_35)",
          _ungrounded(item("message_35", effective_date="2026-07-24"), TEXT["message_35"]), [])
    # Currency guessed for a message that names none (a payday-date move).
    check("G8 unstated currency rejected (message_05)",
          _ungrounded(item("message_05", currency="USD", effective_date="2024-09-23"),
                      TEXT["message_05"]), ["currency"])

    flagged = [r.source_id for evs in EC.load_messages().values() for r in evs
               if _ungrounded(r.to_json(), TEXT[r.source_id])]
    check("G9 every record in the shipped cache passes", flagged, [])

    # Bedrock asks for numbers as strings; nothing else in the schema may change.
    schema = llm._numbers_as_strings({"type": "object", "properties": {
        "a": {"type": ["number", "null"]}, "b": {"type": "number"},
        "c": {"type": "string", "enum": ["x"]},
        "d": {"type": "array", "items": {"type": "object", "properties": {"e": {"type": "number"}}}}}})
    check("G10 number slots become strings, others untouched",
          [str(schema["properties"][k]["type"]) for k in "abc"]
          + [schema["properties"]["d"]["items"]["properties"]["e"]["type"]],
          ["['string', 'null']", "string", "string", "string"])

    print(f"\n{'=' * 70}\npassed {len(PASS)}   failed {len(FAIL)}")
    if FAIL:
        print("FAILED:", ", ".join(FAIL))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
