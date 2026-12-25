"""Diff two prediction files: what a change did to the rows that have no labels.

    python scripts/compare.py old.csv new.csv --key id [--ignore explanation]
                              [--order reject,defer,approve --order-column decision]

Inputs may be CSV, JSON, JSONL, Excel or Parquet. Prints every changed row, a count per column, and category moves. With --order,
moves toward the later (more favourable) end are flagged: check those by hand.
Read it as: far more rows changed than the change should touch -> stop and find out why.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tk_io import read_keyed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--key", required=True)
    ap.add_argument("--ignore", default="", help="comma-separated columns to skip (free text)")
    ap.add_argument("--order-column", default="")
    ap.add_argument("--order", default="", help="comma-separated values, least to most favourable")
    ap.add_argument("--quiet", action="store_true", help="summary only")
    a = ap.parse_args()
    old, new = read_keyed(a.old, a.key), read_keyed(a.new, a.key)
    ignore = {a.key, *filter(None, a.ignore.split(","))}
    rank = {v: i for i, v in enumerate(filter(None, a.order.split(",")))}
    per_col, moves, changed = Counter(), Counter(), 0

    for rid, n in new.items():
        o = old.get(rid)
        if o is None:
            print(f"{rid}: NEW ROW")
            continue
        diffs = [c for c in n if c not in ignore and o.get(c) != n[c]]
        if not diffs:
            continue
        changed += 1
        per_col.update(diffs)
        if a.order_column:
            moves[(o.get(a.order_column, ""), n.get(a.order_column, ""))] += 1
        if not a.quiet:
            print(rid, " | ".join(f"{c}: {o.get(c)!r} -> {n[c]!r}" for c in diffs))
    for rid in old.keys() - new.keys():
        print(f"{rid}: ROW REMOVED")

    print(f"\n{changed}/{len(new)} rows changed")
    for col, k in per_col.most_common():
        print(f"   {col:36} {k}")
    if a.order_column:
        print(f"\n{a.order_column} moves (old -> new):")
        for (x, y), k in moves.most_common():
            if x != y:
                flag = "   <- more favourable: check by hand" if rank.get(y, -1) > rank.get(x, -1) >= 0 else ""
                print(f"   {x:28} -> {y:28} {k}{flag}")


if __name__ == "__main__":
    main()
