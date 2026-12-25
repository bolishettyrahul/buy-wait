"""Diff two output files: what moved across all 250 rows, not just the 25 samples.

    python code/evaluation/compare.py old_output.csv new_output.csv

The sample scorecard says whether the 25 got better; this says what a change did
to the rows that have no answer key. Read it as:
  * row count far above what the change should touch -> find out why first
  * status moves towards affordable -> the risky direction; check rows by hand
"""
from __future__ import annotations

import csv
import sys
from collections import Counter

IGNORE = {"request_id", "decision_explanation"}

# Least to most affordable: a move up this list tells the user more is safe.
RANK = {"not_affordable": 0, "affordable_later": 1, "affordable_with_plan": 2, "affordable_now": 3}


def read(path: str) -> dict[str, dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        return {r["request_id"]: r for r in csv.DictReader(f)}


def main(old_path: str, new_path: str) -> None:
    old, new = read(old_path), read(new_path)
    per_column: Counter = Counter()
    status_moves: Counter = Counter()
    changed = 0

    for rid, n in new.items():
        o = old.get(rid)
        if o is None:
            print(f"{rid}: NEW ROW")
            continue
        diffs = [c for c in n if c not in IGNORE and o.get(c) != n[c]]
        if not diffs:
            continue
        changed += 1
        per_column.update(diffs)
        status_moves[(o["affordability_status"], n["affordability_status"])] += 1
        print(rid, " | ".join(f"{c}: {o.get(c)!r} -> {n[c]!r}" for c in diffs))
    for rid in old.keys() - new.keys():
        print(f"{rid}: ROW REMOVED")

    print(f"\n{changed}/{len(new)} rows changed")
    for col, k in per_column.most_common():
        print(f"   {col:32} {k}")

    print("\nstatus moves (old -> new):")
    for (a, b), k in status_moves.most_common():
        if a != b:
            risky = "   <- more affordable: check by hand" if RANK.get(b, 0) > RANK.get(a, 0) else ""
            print(f"   {a:22} -> {b:22} {k}{risky}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
