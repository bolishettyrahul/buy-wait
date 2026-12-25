"""FX component tests.

Covers the real dataset plus synthetic tables for situations this dataset cannot
produce (varying rates, gaps, unknown currencies) so the ladder is pinned even
though those branches are currently unreachable in production.

    python code/evaluation/fx_test.py
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import fx as FX  # noqa: E402
import io_layer  # noqa: E402
import synth  # noqa: E402

PASS, FAIL = [], []


def check(name: str, got, want, tol=1e-9):
    ok = (isinstance(got, str) and got == want) or (
        not isinstance(got, str) and abs(got - want) <= tol
    )
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<58} got={got!r} want={want!r}")


def raises(name: str, fn):
    try:
        fn()
    except FX.FxUnavailable:
        PASS.append(name)
        print(f"  PASS  {name:<58} raised FxUnavailable")
    except Exception as exc:  # noqa: BLE001
        FAIL.append(name)
        print(f"  FAIL  {name:<58} raised {type(exc).__name__}: {exc}")
    else:
        FAIL.append(name)
        print(f"  FAIL  {name:<58} did not raise")


def table(rows):
    return synth.fx_table(rows)


def main() -> None:
    real = FX.FxTable(io_layer.load().rates)

    print("\nT1  exact date present -> that row wins")
    c = real.explain(100, "USD", "INR", "2026-09-15")
    check("T1 basis is exact", c.basis, "exact")
    check("T1 uses the 83.33 row", c.amount, 8333.0, 1e-6)

    print("\nT2  varying pair: exact date must beat any fallback")
    t = table([
        ("2024-01-10", "USD", "INR", 80.0),
        ("2024-02-10", "USD", "INR", 90.0),
        ("2024-03-10", "USD", "INR", 100.0),
    ])
    check("T2 exact middle row", t.convert(1, "USD", "INR", "2024-02-10"), 90.0)
    check("T2 exact first row", t.convert(1, "USD", "INR", "2024-01-10"), 80.0)
    check("T2 basis is exact not prior", t.explain(1, "USD", "INR", "2024-03-10").basis, "exact")

    print("\nT3  missing date + constant pair -> the pair rate")
    c = real.explain(100, "USD", "INR", "2026-09-04")   # the date that crashed the run
    check("T3 resolves", round(c.amount, 2), 8333.0)
    check("T3 basis is prior (a real earlier row exists)", c.basis, "prior")

    print("\nT4  missing date + VARYING pair -> nearest PRIOR, never future")
    check("T4 between rows uses the earlier one", t.convert(1, "USD", "INR", "2024-02-20"), 90.0)
    check("T4 after last row uses last", t.convert(1, "USD", "INR", "2025-12-31"), 100.0)
    check("T4 basis is prior", t.explain(1, "USD", "INR", "2024-02-20").basis, "prior")
    raises("T4 before first row does not extrapolate back",
           lambda: t.convert(1, "USD", "INR", "2023-01-01"))

    print("\nT4b no look-ahead: as_of hides later rows")
    check("T4b as_of caps to the 80.0 row",
          t.convert(1, "USD", "INR", "2024-03-10", as_of="2024-01-15"), 80.0)

    print("\nT5  nothing available -> FxUnavailable, never a guess")
    raises("T5 unknown target currency", lambda: real.convert(1, "USD", "XYZ", "2026-09-15"))
    raises("T5 unknown source currency", lambda: real.convert(1, "XYZ", "INR", "2026-09-15"))
    raises("T5 no date supplied", lambda: real.convert(1, "USD", "INR", None))

    print("\nT6  reverse-pair: direct rate must beat the reciprocal")
    # Real table carries BOTH USD->EUR=0.92 and EUR->USD=1.09; 1/1.09=0.917431.
    c = real.explain(100, "USD", "EUR", "2026-03-15")
    check("T6 USD->EUR uses the direct 0.92", c.rate, 0.92, 1e-9)
    check("T6 basis is exact, not reciprocal", c.basis, "exact")
    c = real.explain(100, "EUR", "USD", "2026-09-15")
    check("T6 EUR->USD uses the direct 1.09", c.rate, 1.09, 1e-9)
    # And a one-directional pair still inverts correctly.
    c = real.explain(100, "INR", "USD", "2026-09-15")
    check("T6 INR->USD inverts 83.33", round(c.rate, 8), round(1 / 83.33, 8))
    check("T6 basis is reciprocal_exact", c.basis, "reciprocal_exact")

    print("\nT7  identity and every supplied pair resolve")
    check("T7 identity", real.convert(42.0, "INR", "INR", "2026-09-15"), 42.0)
    for frm, to in [("EUR", "USD"), ("EUR", "ZAR"), ("USD", "EUR"), ("USD", "IDR"), ("USD", "INR")]:
        c = real.explain(1, frm, to, "2026-01-15")
        check(f"T7 {frm}->{to} resolves", c.rate > 0, True)

    print("\nT8  chained conversion is refused, not invented")
    raises("T8 EUR->INR has no direct or inverse pair",
           lambda: real.convert(1, "EUR", "INR", "2026-01-15"))

    print("\nT9  every real foreign event converts at its settlement date")
    data = io_layer.load()
    profiles = data.profiles[["user_id", "home_currency"]].reset_index(drop=True)
    ev = data.events.merge(profiles, on="user_id")
    foreign = ev[(ev.currency != ev.home_currency) & (ev.direction != "non_cash")]
    bad = []
    for row in foreign.itertuples():
        try:
            real.convert(1.0, row.currency, row.home_currency, row.settlement_date)
        except FX.FxUnavailable as exc:
            bad.append((row.event_id, str(exc)))
    check(f"T9 all {len(foreign)} foreign events convert", len(bad), 0)
    for event_id, msg in bad[:5]:
        print("     ", event_id, msg)

    print(f"\n{'=' * 70}\npassed {len(PASS)}   failed {len(FAIL)}")
    if FAIL:
        print("FAILED:", ", ".join(FAIL))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
