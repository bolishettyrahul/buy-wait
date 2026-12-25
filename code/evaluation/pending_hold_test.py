"""Pending debits are reserved twice: a hold on request_date AND the charge on settlement.

Found 2026-10-21 by backing the true trough out of each labelled sample. On
request_03/04/20/21 the label's trough sat below ours by exactly one pending
(or scheduled) debit, to within a fifth of a day of variable spending. Adding the
hold for PENDING debits only moved the 25-sample scorecard to status F1
0.916 -> 0.968, amount-within-1% 11 -> 14, earliest-date 22 -> 23, method F1 and
plan unchanged. Doubling SCHEDULED debits as well scored lower (13 within 1%), so
scheduled rows keep a single entry.

    python code/evaluation/pending_hold_test.py
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import fx  # noqa: E402
import io_layer  # noqa: E402
import state as S  # noqa: E402

PASS, FAIL = [], []


def check(name: str, got, want) -> None:
    ok = got == want
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<62} got={got!r} want={want!r}")


def entries(st, event_id: str) -> list[tuple[str, float]]:
    return sorted((w.date().isoformat(), round(s, 2)) for w, s, e in st.explicit
                  if e in (event_id, f"{event_id}:hold"))


def main() -> None:
    data = io_layer.load()
    rates = fx.FxTable(data.rates)
    req = data.samples.set_index("request_id")

    r = req.loc["request_20"]   # event_1787: pending debit INR 4,470 settling 2026-02-08
    st = S.build_state(data, rates, r.user_id, r.request_date)
    check("P1 pending debit: hold on request_date + charge on settlement",
          entries(st, "event_1787"), [("2026-02-07", -4470.0), ("2026-02-08", -4470.0)])
    check("P2 pending credit still ignored (event_1785 refund)", entries(st, "event_1785"), [])

    r = req.loc["request_04"]   # event_357: SCHEDULED school fee - no hold
    st = S.build_state(data, rates, r.user_id, r.request_date)
    check("P3 scheduled debit keeps a single entry",
          entries(st, "event_357"), [("2024-06-11", -1704300.0)])

    print(f"\n{'=' * 70}\npassed {len(PASS)}   failed {len(FAIL)}")
    if FAIL:
        print("FAILED:", ", ".join(FAIL))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
