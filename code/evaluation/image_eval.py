"""Score the Gemini image reader against the manually verified readings.

cache/image_amounts.json is a hand-checked reading of all 16 documents and is the
ground truth here. The image rows of cache/evidence.jsonl are what the model produced.

This is an objective check, not a judge: the answer is a number printed on a page,
so exact-match on (amount, currency) is the whole rubric. The `field` label is
reported alongside because a right number read off the wrong line is luck, and
the label is what makes that visible.
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from extract.cache import IMAGE_FILE, load_image_readings  # noqa: E402


def main() -> int:
    got = load_image_readings()
    if not got:
        print("no model readings in the ledger; run "
              "`python -m extract.run_extract images` first")
        return 1

    truth = {k: v for k, v in json.loads(IMAGE_FILE.read_text(encoding="utf-8")).items()
             if not k.startswith("_")}

    print("=" * 104)
    print("IMAGE EXTRACTOR - gemini-2.5-flash vs the manually verified readings")
    print("=" * 104)
    print(f"{'event':<14}{'truth':>14} {'cur':<5}{'model':>14} {'cur':<5}"
          f"{'amount':<9}{'field (truth -> model)'}")

    hits = cur_hits = 0
    misses = []
    for event_id, want in sorted(truth.items()):
        mine = got.get(event_id, {})
        same = mine.get("amount") is not None and abs(
            float(mine["amount"]) - float(want["amount"])) < 0.01
        same_cur = mine.get("currency") == want.get("currency")
        hits += same
        cur_hits += same_cur
        if not (same and same_cur):
            misses.append((event_id, want, mine))
        print(f"{event_id:<14}{float(want['amount']):>14,.2f} {want['currency']:<5}"
              f"{(float(mine['amount']) if mine.get('amount') is not None else 0):>14,.2f} "
              f"{str(mine.get('currency')):<5}{'OK' if same else 'WRONG':<9}"
              f"{want.get('field')} -> {mine.get('field')}")

    n = len(truth)
    print(f"\n  amount exact match   : {hits}/{n}")
    print(f"  currency exact match : {cur_hits}/{n}")
    missing = [e for e in truth if e not in got]
    if missing:
        print(f"  not read at all      : {missing}")

    if misses:
        print("\nDisagreements - the verified reading's note explains which line is correct:")
        for event_id, want, mine in misses:
            print(f"\n  {event_id}: verified {want['currency']} {want['amount']} "
                  f"[{want.get('field')}]")
            print(f"           model    {mine.get('currency')} {mine.get('amount')} "
                  f"[{mine.get('field')}] conf={mine.get('confidence')}")
            if want.get("note"):
                print(f"           note: {want['note']}")

    print("\n" + "=" * 104)
    if hits == n and cur_hits == n:
        print("VERDICT: the model reproduces every verified reading. Either cache is safe to ship.")
    else:
        print(f"VERDICT: {n - hits} amount disagreement(s). The verified cache ships; the model")
        print("readings are reported here so the gap is documented rather than hidden.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
