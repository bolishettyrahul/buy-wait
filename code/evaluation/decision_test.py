"""Decision-layer branch tests against synthetic states.

The decision table (plan.md section 1.4) is closed, so every branch can be driven
directly with a hand-built FinancialState. This isolates the decision logic from
forecast error: these tests say nothing about whether the trough is accurate,
only that a given trough produces the right label.
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import decide as D  # noqa: E402
from state import FinancialState, Recurring  # noqa: E402

RD = pd.Timestamp("2025-01-10")
RESULTS: list[tuple[bool, str, str]] = []


def state(balance: float, minimum: float, *, recurring=None, explicit=None) -> FinancialState:
    return FinancialState(
        user_id="u", home_currency="EUR", opening_balance=balance, minimum_balance=minimum,
        request_date=RD, horizon_end=RD + pd.Timedelta(days=90),
        explicit=explicit or [], recurring=recurring or [], variable_daily={},
    )


def profile(methods, *, max_inst=None, protect=(), reduce=(), stop=()):
    return pd.Series({
        "home_currency": "EUR",
        "payment_methods_user_will_consider": list(methods),
        "max_installment_months": max_inst,
        "expense_categories_to_protect": list(protect),
        "expense_categories_user_is_willing_to_reduce": list(reduce),
        "expense_categories_user_is_willing_to_stop": list(stop),
    })


def request(amount, *, allows_partial=False, deadline_days=60):
    return pd.Series({
        "request_id": "r", "user_id": "u", "request_date": RD,
        "requested_amount": amount,
        "desired_completion_date": RD + pd.Timedelta(days=deadline_days),
        "allows_partial_payment": allows_partial,
    })


def options(rows=()):
    cols = ["payment_option_id", "request_id", "payment_method", "payment_amount",
            "number_of_payments", "first_payment_date", "payment_frequency_days",
            "financing_fee", "total_payable_amount"]
    return pd.DataFrame(list(rows), columns=cols)


def installment(option_id, amount, n, start_offset, freq, total):
    return (option_id, "r", "installments", amount, n,
            RD + pd.Timedelta(days=start_offset), freq, total - amount * n, total)


def check(name: str, got, want):
    ok = got == want
    RESULTS.append((ok, name, f"got={got!r} want={want!r}"))
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<52} got={got!r} want={want!r}")


def main() -> None:
    print("\nD1  affordable_now: trough clears the full amount and user accepts full_payment")
    d = D.decide(state(10_000, 1_000), request(5_000), profile(["full_payment"]), options())
    check("D1 status", d.affordability_status, "affordable_now")
    check("D1 method", d.recommended_payment_method, "full_payment")
    check("D1 safe == requested", d.amount_safe_to_pay, 5_000.0)
    check("D1 earliest == request_date", d.earliest_date, RD)
    check("D1 single payment today", d.payments, [(RD, 5_000.0)])

    print("\nD2  capacity exists but full_payment not accepted -> installments, "
          "earliest still == request_date (preference-blind)")
    opts = options([installment("o1", 1_800.0, 3, 5, 30, 5_400.0)])
    d = D.decide(state(10_000, 1_000), request(5_000, deadline_days=70),
            profile(["installments"], max_inst=6), opts)
    check("D2 status", d.affordability_status, "affordable_with_plan")
    check("D2 method", d.recommended_payment_method, "installments")
    check("D2 earliest ignores method preference", d.earliest_date, RD)
    check("D2 three payments", len(d.payments), 3)

    print("\nD3  installments rejected when the plan overruns the deadline")
    opts = options([installment("o1", 1_800.0, 3, 5, 30, 5_400.0)])
    d = D.decide(state(10_000, 1_000), request(5_000, deadline_days=20),
            profile(["installments"], max_inst=6), opts)
    check("D3 falls through to not_recommended", d.recommended_payment_method, "not_recommended")

    print("\nD4  installments rejected when n exceeds max_installment_months")
    opts = options([installment("o1", 1_800.0, 3, 5, 30, 5_400.0)])
    d = D.decide(state(10_000, 1_000), request(5_000, deadline_days=70),
            profile(["installments"], max_inst=2), opts)
    check("D4 n=3 > max=2 rejected", d.recommended_payment_method, "not_recommended")

    print("\nD5  blank max_installment_months means the user will not consider installments")
    opts = options([installment("o1", 1_800.0, 3, 5, 30, 5_400.0)])
    d = D.decide(state(10_000, 1_000), request(5_000, deadline_days=70),
            profile(["installments"], max_inst=float("nan")), opts)
    check("D5 blank max rejects installments", d.recommended_payment_method, "not_recommended")

    print("\nD6  cheaper plan wins on total paid (partial 5,000 vs installments 5,400)")
    opts = options([installment("o1", 1_800.0, 3, 5, 30, 5_400.0)])
    salary = [Recurring("e", "Payroll credit", "salary", "credit", 4_000.0, 30,
                        RD - pd.Timedelta(days=25), "fixed", None)]
    d = D.decide(state(3_000, 1_000, recurring=salary), request(5_000, allows_partial=True),
            profile(["partial_payment", "installments"], max_inst=6), opts)
    check("D6 prefers partial on total cost", d.recommended_payment_method, "partial_payment")
    check("D6 exactly two payments", len(d.payments), 2)
    check("D6 payments sum to requested",
          round(sum(a for _, a in d.payments), 2), 5_000.0)
    check("D6 first payment on request_date", d.payments[0][0], RD)

    print("\nD7  wait: full payment unsafe today, safe later, user accepts full_payment")
    salary = [Recurring("e", "Payroll credit", "salary", "credit", 4_000.0, 30,
                        RD - pd.Timedelta(days=25), "fixed", None)]
    d = D.decide(state(3_000, 1_000, recurring=salary), request(5_000),
            profile(["full_payment"]), options())
    check("D7 status", d.affordability_status, "affordable_later")
    check("D7 method", d.recommended_payment_method, "wait")
    check("D7 single payment at earliest", len(d.payments), 1)
    check("D7 payment date == earliest", d.payments[0][0], d.earliest_date)

    print("\nD8  wait requires full_payment in methods")
    d = D.decide(state(3_000, 1_000, recurring=salary), request(5_000),
            profile(["partial_payment"]), options())
    check("D8 no full_payment -> not_recommended", d.recommended_payment_method, "not_recommended")

    print("\nD9  not_affordable: capacity never arrives")
    d = D.decide(state(1_500, 1_000), request(5_000), profile(["full_payment"]), options())
    check("D9 status", d.affordability_status, "not_affordable")
    check("D9 method", d.recommended_payment_method, "not_recommended")
    check("D9 empty plan", d.payments, [])
    check("D9 earliest empty when no capacity", d.earliest_date, None)

    print("\nD10 method-dead but capacity exists -> earliest still populated "
          "(INCLUDE_CAPACITY_DATE_WHEN_NOT_AFFORDABLE)")
    # Accepts only partial, but the request forbids partial: no viable method at all.
    d = D.decide(state(10_000, 1_000), request(5_000, allows_partial=False),
            profile(["partial_payment"]), options())
    check("D10 status", d.affordability_status, "not_affordable")
    check("D10 method", d.recommended_payment_method, "not_recommended")
    check("D10 earliest populated despite no viable method", d.earliest_date, RD)

    print("\nD11 partial requires allows_partial AND user acceptance AND 0 < safe < requested")
    salary = [Recurring("e", "Payroll credit", "salary", "credit", 4_000.0, 30,
                        RD - pd.Timedelta(days=25), "fixed", None)]
    d = D.decide(state(3_000, 1_000, recurring=salary), request(5_000, allows_partial=False),
            profile(["partial_payment"]), options())
    check("D11 request forbids partial", d.recommended_payment_method, "not_recommended")

    print("\nD12 spending changes make today safe -> affordable_with_plan + full_payment, "
          "and amount_safe_to_pay stays PRE-change")
    flexible = [
        Recurring("sub1", "Family streaming plan", "streaming", "debit", 600.0, 30,
                  RD - pd.Timedelta(days=5), "stoppable", None),
    ]
    d = D.decide(state(6_200, 1_000, recurring=flexible), request(5_000),
            profile(["full_payment"], stop=["streaming"]), options())
    check("D12 status", d.affordability_status, "affordable_with_plan")
    check("D12 method", d.recommended_payment_method, "full_payment")
    check("D12 change selected", [c[1] for c in (d.changes or [])], ["sub1"])
    check("D12 safe is PRE-change (< requested)", d.amount_safe_to_pay < 5_000.0, True)
    check("D12 plan pays full amount today", d.payments, [(RD, 5_000.0)])

    print("\nD13 protected category is never touched")
    d = D.decide(state(6_200, 1_000, recurring=flexible), request(5_000),
            profile(["full_payment"], stop=["streaming"], protect=["streaming"]), options())
    check("D13 protected -> no change, not_recommended",
          d.recommended_payment_method, "not_recommended")

    print("\nD14 category the user will not stop is never stopped")
    d = D.decide(state(6_200, 1_000, recurring=flexible), request(5_000),
            profile(["full_payment"], stop=["dining"]), options())
    check("D14 category not permitted -> not_recommended",
          d.recommended_payment_method, "not_recommended")

    failed = [r for r in RESULTS if not r[0]]
    print(f"\n{'=' * 70}\npassed {len(RESULTS) - len(failed)}   failed {len(failed)}")
    if failed:
        for _, name, detail in failed:
            print("  FAILED:", name, detail)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
