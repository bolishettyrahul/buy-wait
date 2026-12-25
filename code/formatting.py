"""Output number formatting, shared by every producer of an output.csv field.

The labelled data uses TWO different conventions and request_06 shows both in one
row: amount_safe_to_pay is 603.3 while its payment_plan is 2026-01-03:620.40.
Keeping these in one module stops the two from drifting - an earlier copy in
changes.py had lost the rounding guard that stops 0.1+0.2 style error reaching
the CSV.
"""
from __future__ import annotations

# Binary floating point leaves values a hair under the intended cent, so nudge
# before rounding: without it 620.40 can format as 620.39.
_EPS = 1e-9


def fmt_plan_amount(value: float) -> str:
    """Plan and spending-change amounts: exactly 2dp when fractional, else integer.

    '2024-05-15:941.60', '2024-03-03:25256'
    """
    rounded = round(float(value) + _EPS, 2)
    return str(int(rounded)) if float(rounded).is_integer() else f"{rounded:.2f}"


def fmt_safe_amount(value: float) -> str:
    """amount_safe_to_pay: trailing zeros stripped. '603.3', '462', '17229139.2'"""
    rounded = round(float(value) + _EPS, 2)
    if float(rounded).is_integer():
        return str(int(rounded))
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


def fmt_money(value: float, currency: str) -> str:
    """Explanation amounts, with thousands separators. 'ZAR 25,256'"""
    rounded = round(float(value) + _EPS, 2)
    if float(rounded).is_integer():
        return f"{currency} {int(rounded):,}"
    return f"{currency} {rounded:,.2f}"
