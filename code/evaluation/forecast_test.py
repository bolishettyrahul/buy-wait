"""Forecaster behaviour tests (dup.md steps 7-14, 17-19, 23).

Each test drives ONE rule with a synthetic dataset, so a failure names the rule.
A passing test proves the rule behaves as specified. It does NOT prove the rule
is the right rule for the hidden ground truth.
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import forecast as F  # noqa: E402
import state as S  # noqa: E402
import synth  # noqa: E402
from extract.contract import Evidence  # noqa: E402

RD = synth.RD
RESULTS: list[tuple[bool, str, str]] = []


def check(name, got, want, tol=1e-6):
    ok = got == want if isinstance(want, (str, bool, int, type(None))) else abs(got - want) <= tol
    RESULTS.append((ok, name, f"got={got!r} want={want!r}"))
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<56} got={got!r} want={want!r}")


def build(events, **kw):
    evidence = kw.pop("evidence", None)
    images = kw.pop("images", None)
    rates = kw.pop("rates", None)
    data = synth.dataset(events, **kw)
    table = synth.fx_table(rates)
    return S.build_state(data, table, synth.USER, RD, evidence=evidence, image_amounts=images)


def credits(st):
    return [x for x in st.recurring if x.direction == "credit"]


def total_income(st):
    out = sum(s for _, s, _ in st.explicit if s > 0)
    for x in credits(st):
        for when in x.occurrences(st.request_date, st.horizon_end):
            if (x.event_id, when.normalize()) not in st.suppressed_occurrences:
                out += x.amount
    return out


def main() -> None:
    # ---------------------------------------------------------------- opening
    print("\nF1  OPENING BALANCE - day 0 equals current_available_balance exactly")
    st = build(synth.series("s", "Payroll credit", "salary", "credit", 3_000.0,
                            first=RD - pd.Timedelta(days=95), step_days=30, count=3),
               balance=7_500.0)
    curve = F.build_curve(st)
    check("F1 day 0 == opening balance", curve.balance[0], 7_500.0)

    # ------------------------------------------------------------------ signs
    print("\nF2  TRANSACTION SIGNS - credits add, debits subtract")
    ev = (synth.series("sal", "Payroll credit", "salary", "credit", 50_000.0,
                       first=RD - pd.Timedelta(days=90), step_days=30, count=3)
          + synth.series("rent", "Monthly rent", "rent", "debit", 20_000.0,
                         first=RD - pd.Timedelta(days=90), step_days=30, count=3)
          + [synth.event("ref1", "Merchant refund", "shopping", "credit", 5_000.0,
                         RD + pd.Timedelta(days=5), status="scheduled"),
             synth.event("buy1", "Card purchase", "shopping", "debit", 5_000.0,
                         RD + pd.Timedelta(days=5), status="scheduled")])
    st = build(ev, balance=100_000.0)
    curve = F.build_curve(st)
    net_day6 = curve.balance[6] - curve.balance[4]
    check("F2 refund + purchase on same day net to zero", round(net_day6, 2), 0.0)
    monthly = sum(x.amount if x.direction == "credit" else -x.amount for x in st.recurring)
    check("F2 salary 50k - rent 20k = +30k net monthly", round(monthly, 2), 30_000.0)

    # ------------------------------------------------------------- duplicates
    print("\nF3  DUPLICATE TRANSACTIONS - one economic event enters once")
    ev = (synth.series("p", "Payroll credit", "salary", "credit", 4_000.0,
                       first=RD - pd.Timedelta(days=120), step_days=30, count=4)
          + [synth.event("next", "Next confirmed salary", "salary", "credit", 4_000.0,
                         RD + pd.Timedelta(days=5), status="scheduled")])
    st = build(ev)
    # 90 days from the request date contains exactly 3 monthly salaries.
    check("F3 salary counted 3x not 4x over 90 days", round(total_income(st), 2), 12_000.0)
    check("F3 one occurrence suppressed", len(st.suppressed_occurrences), 1)

    print("\nF3b DIFFERENT AMOUNTS ARE DIFFERENT EVENTS - no false merge")
    ev = (synth.series("g", "Fresh food shop", "groceries", "debit", 200.0,
                       first=RD - pd.Timedelta(days=120), step_days=30, count=4)
          + [synth.event("inv", "Large grocery tax invoice", "groceries", "debit", 8_000.0,
                         RD + pd.Timedelta(days=6), status="pending")])
    st = build(ev)
    check("F3b large one-off invoice NOT merged", len(st.suppressed_occurrences), 0)

    print("\nF3c CONFIRMED INCOME SUPERSEDES A DIFFERENT PROJECTED AMOUNT")
    ev = (synth.series("p", "Payroll credit", "salary", "credit", 4_000.0,
                       first=RD - pd.Timedelta(days=120), step_days=30, count=4)
          + [synth.event("next", "Next confirmed salary", "salary", "credit", 2_500.0,
                         RD + pd.Timedelta(days=5), status="scheduled")])
    st = build(ev)
    check("F3c confirmed 2500 replaces projected 4000", len(st.suppressed_occurrences), 1)

    # ---------------------------------------------------------- one-off income
    print("\nF4  ONE-OFF INCOME - a bonus never becomes recurring income")
    ev = synth.series("b", "Quarterly performance bonus", "salary", "credit", 9_000.0,
                      first=RD - pd.Timedelta(days=90), step_days=30, count=3)
    st = build(ev)
    check("F4 bonus projects no future income", len(credits(st)), 0)

    print("\nF4b commission is one-off too")
    ev = synth.series("c", "Monthly sales commission", "salary", "credit", 1_200.0,
                      first=RD - pd.Timedelta(days=90), step_days=30, count=3)
    check("F4b commission projects nothing", len(credits(build(ev))), 0)

    # --------------------------------------------------------- terminal income
    print("\nF5  TERMINAL INCOME - a closed payroll projects nothing")
    ev = (synth.series("p", "Payroll credit", "salary", "credit", 4_000.0,
                       first=RD - pd.Timedelta(days=120), step_days=30, count=3)
          + [synth.event("fin", "Final employer payroll", "salary", "credit", 4_000.0,
                         RD - pd.Timedelta(days=25))])
    check("F5 'Final employer payroll' stops the stream", len(credits(build(ev))), 0)

    ev = (synth.series("p", "Payroll credit", "salary", "credit", 4_000.0,
                       first=RD - pd.Timedelta(days=120), step_days=30, count=3)
          + [synth.event("prev", "Previous employer payroll", "salary", "credit", 4_000.0,
                         RD - pd.Timedelta(days=25))])
    check("F5b 'Previous employer payroll' also terminal", len(credits(build(ev))), 0)

    print("\nF5c a one-off AFTER a terminal row must not revive the stream")
    ev = (synth.series("p", "Payroll credit", "salary", "credit", 4_000.0,
                       first=RD - pd.Timedelta(days=150), step_days=30, count=3)
          + [synth.event("fin", "Final employer payroll", "salary", "credit", 4_000.0,
                         RD - pd.Timedelta(days=40)),
             synth.event("arr", "Promotion arrears payment", "salary", "credit", 800.0,
                         RD - pd.Timedelta(days=10))])
    check("F5c one-off after terminal does not revive", len(credits(build(ev))), 0)

    # ----------------------------------------------------------------- cadence
    print("\nF6  INCOME CADENCE - weekly gig income is detected, not dropped")
    ev = synth.series("g", "Weekly app earnings", "salary", "credit", 900.0,
                      first=RD - pd.Timedelta(days=70), step_days=7, count=10)
    st = build(ev)
    check("F6 weekly stream detected", len(credits(st)), 1)
    check("F6 cadence is 7 days", credits(st)[0].freq_days if credits(st) else 0, 7)

    print("\nF7  CADENCE BOUNDARIES - accepted windows are 6-8, 13-16, 25-35 days")
    for gap, accepted in ((5, False), (6, True), (8, True), (9, False),
                          (13, True), (16, True), (17, False),
                          (24, False), (25, True), (35, True), (36, False)):
        ev = synth.series("x", "Some income", "salary", "credit", 100.0,
                          first=RD - pd.Timedelta(days=gap * 4), step_days=gap, count=5)
        got = len(credits(build(ev))) == 1
        check(f"F7 gap={gap:>2}d accepted={accepted}", got, accepted)

    # ------------------------------------------------------------------ stale
    print("\nF8  STALE SERIES - a lapsed commitment is not projected")
    ev = synth.series("s", "Old subscription", "streaming", "debit", 50.0,
                      first=RD - pd.Timedelta(days=190), step_days=30, count=4)
    st = build(ev)  # last occurrence is 100 days before RD, > 1.5 cycles
    check("F8 lapsed series dropped", len([x for x in st.recurring if x.direction == "debit"]), 0)

    ev = synth.series("s", "Live subscription", "streaming", "debit", 50.0,
                      first=RD - pd.Timedelta(days=95), step_days=30, count=4)
    st = build(ev)  # last occurrence 5 days before RD
    check("F8b live series kept", len([x for x in st.recurring if x.direction == "debit"]), 1)

    # --------------------------------------------------------------- variable
    print("\nF9  VARIABLE SPENDING - spread daily, starting the day AFTER day 0")
    ev = [synth.event(f"v{i}", f"Market trip {i}", "groceries", "debit", 60.0,
                      RD - pd.Timedelta(days=d))
          for i, d in enumerate((10, 20, 30, 40, 50, 60))]
    st = build(ev, balance=5_000.0)
    curve = F.build_curve(st)
    check("F9 day 0 untouched by variable spend", curve.balance[0], 5_000.0)
    per_day = sum(st.variable_daily.values())
    check("F9 day 1 drops by exactly one day's rate",
          round(curve.balance[0] - curve.balance[1], 6), round(per_day, 6))

    print("\nF10 SPAN CORRECTION - n payments span (n-1) intervals")
    # 6 payments, 10 days apart: raw span 50, corrected period 60.
    ev = [synth.event(f"v{i}", f"Trip {i}", "groceries", "debit", 30.0,
                      RD - pd.Timedelta(days=60 - 10 * i)) for i in range(6)]
    st = build(ev)
    rate = st.variable_daily.get("groceries", 0.0)
    check("F10 rate = total/(span+gap) = 180/60 = 3.0/day", round(rate, 6), 3.0)

    # --------------------------------------------------------- effective dates
    print("\nF11 EFFECTIVE DATES - a salary change applies from its stated date")
    base = synth.series("p", "Payroll credit", "salary", "credit", 4_000.0,
                        first=RD - pd.Timedelta(days=120), step_days=30, count=4)
    for label, offset in (("request_date", 0), ("request_date+1", 1),
                          ("payday", 20), ("late", 60)):
        when = RD + pd.Timedelta(days=offset)
        evid = [Evidence(source_id="m1", user_id=synth.USER, intent="salary_increase",
                         amount=6_000.0, currency="EUR",
                         effective_date=when.strftime("%Y-%m-%d"))]
        st = build(base, evidence=evid)
        amounts = {round(x.amount, 2) for x in credits(st)}
        check(f"F11 effective {label}: amount becomes 6000", amounts == {6_000.0}, True)

    print("\nF12 MESSAGE-DRIVEN CASH FLOWS")
    evid = [Evidence(source_id="m", user_id=synth.USER, intent="employment_ended")]
    check("F12 employment_ended removes all salary",
          len(credits(build(base, evidence=evid))), 0)
    evid = [Evidence(source_id="m", user_id=synth.USER, intent="invoice_approved",
                     amount=2_500.0, currency="EUR",
                     effective_date=(RD + pd.Timedelta(days=10)).strftime("%Y-%m-%d"))]
    st = build(base, evidence=evid)
    check("F12b invoice_approved adds a one-off credit",
          any(s == 2_500.0 for _, s, _ in st.explicit), True)
    evid = [Evidence(source_id="m", user_id=synth.USER, intent="scam_ignore",
                     amount=99_999.0, currency="EUR")]
    st_scam = build(base, evidence=evid)
    st_plain = build(base)
    check("F12c scam_ignore changes nothing",
          round(F.build_curve(st_scam).trough(), 2),
          round(F.build_curve(st_plain).trough(), 2))

    print("\nF13 IMAGE-DERIVED CASH FLOWS - a blank amount is never zero")
    ev = base + [synth.event("blank", "Outstanding rent balance", "rent", "debit",
                             None, RD + pd.Timedelta(days=4), status="scheduled")]
    st_no = build(ev)
    st_yes = build(ev, images={"blank": {"amount": 900.0, "currency": "EUR"}})
    check("F13 without the image the row is absent",
          any(eid == "blank" for _, _, eid in st_no.explicit), False)
    check("F13b with the image it becomes a 900 debit",
          any(eid == "blank" and s == -900.0 for _, s, eid in st_yes.explicit), True)

    # --------------------------------------------------------------------- FX
    print("\nF14 FX PROPAGATION - the rate flows through to the trough")
    ev = base + [synth.event("usd", "Foreign charge", "shopping", "debit", 1_000.0,
                             RD + pd.Timedelta(days=3), status="scheduled", currency="USD")]
    st_a = build(ev, rates=[("2025-01-15", "USD", "EUR", 0.5)])
    st_b = build(ev, rates=[("2025-01-15", "USD", "EUR", 0.6)])
    a = next(s for _, s, eid in st_a.explicit if eid == "usd")
    b = next(s for _, s, eid in st_b.explicit if eid == "usd")
    check("F14 USD 1000 @0.5 -> EUR 500 debit", round(a, 2), -500.0)
    check("F14b USD 1000 @0.6 -> EUR 600 debit", round(b, 2), -600.0)
    # Assert on the balance AFTER the charge, not the trough: whether the trough
    # falls before or after day 3 depends on the income schedule, which is not
    # what this test is about.
    ca, cb = F.build_curve(st_a), F.build_curve(st_b)
    check("F14c the 100 difference propagates into the curve",
          round(float(ca.balance[-1] - cb.balance[-1]), 2), 100.0)
    check("F14d and is absent before the charge settles",
          round(float(ca.balance[2] - cb.balance[2]), 2), 0.0)

    print("\nF15 FX DATE - conversion uses the SETTLEMENT date, not the event date")
    ev = base + [synth.event("usd2", "Foreign charge", "shopping", "debit", 1_000.0,
                             RD + pd.Timedelta(days=3), status="scheduled", currency="USD",
                             event_date=RD - pd.Timedelta(days=40))]
    st = build(ev, rates=[("2025-01-15", "USD", "EUR", 0.5),
                          (RD - pd.Timedelta(days=40), "USD", "EUR", 0.9),
                          (RD + pd.Timedelta(days=3), "USD", "EUR", 0.4)])
    got = next(s for _, s, eid in st.explicit if eid == "usd2")
    # as_of=request_date hides the settlement-date row, so the last rate KNOWN on
    # the request date applies. Here that is the 0.9 row.
    check("F15 uses the last rate known on request_date (0.9)", round(got, 2), -900.0)
    check("F15b no look-ahead to the 0.4 settlement-date rate", round(got, 2) != -400.0, True)

    # ---------------------------------------------------------------- horizon
    print("\nF16 HORIZON BOUNDARY - [day 0, day 90] inclusive")
    for day, included in ((0, True), (1, True), (89, True), (90, True), (91, False)):
        ev = base + [synth.event("h", "Boundary charge", "shopping", "debit", 777.0,
                                 RD + pd.Timedelta(days=day), status="scheduled")]
        st = build(ev)
        check(f"F16 day {day:>2} included={included}",
              any(eid == "h" for _, _, eid in st.explicit), included)

    # ------------------------------------------------------------- re-anchoring
    print("\nF17 RE-ANCHORED SALARY - a stated payday holds its day of month")
    # Anchoring at stated_date - 30 days and then stepping by calendar month
    # lands one or two days off whenever the previous month is not 30 days long
    # (request_07: told 2024-09-23, projected 09-24).
    paydays = lambda st: [w.date().isoformat() for x in credits(st)  # noqa: E731
                          for w in x.occurrences(st.request_date, st.horizon_end)]
    moved = RD + pd.Timedelta(days=13)                       # 2025-06-23
    evid = [Evidence(source_id="m", user_id=synth.USER, intent="salary_date_changed",
                     effective_date=moved.strftime("%Y-%m-%d"))]
    check("F17a salary_date_changed keeps the 23rd",
          ",".join(paydays(build(base, evidence=evid))), "2025-06-23,2025-07-23,2025-08-23")
    evid = [Evidence(source_id="m", user_id=synth.USER, intent="first_salary", amount=4_000.0,
                     currency="EUR", effective_date="2025-08-15")]   # July has 31 days
    check("F17b first_salary seeds on the 15th",
          ",".join(paydays(build([], evidence=evid))), "2025-08-15")

    failed = [r for r in RESULTS if not r[0]]
    print(f"\n{'=' * 72}\npassed {len(RESULTS) - len(failed)}   failed {len(failed)}")
    if failed:
        for _, name, detail in failed:
            print("  FAILED:", name, detail)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
