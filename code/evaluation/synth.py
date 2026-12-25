"""Synthetic dataset factory for forecaster tests.

Real rows cannot isolate a single behaviour: every user carries dozens of
overlapping series. These builders produce a Dataset containing exactly the
events a test needs, so a failure points at one rule.
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import fx as FX  # noqa: E402
from io_layer import Dataset  # noqa: E402

RD = pd.Timestamp("2025-06-10")
USER = "u1"

EVENT_COLUMNS = [
    "event_id", "user_id", "event_type", "description", "category", "direction",
    "amount", "currency", "event_date", "settlement_date", "status",
    "linked_event_id", "flexibility", "minimum_allowed_amount",
]


def event(eid, desc, category, direction, amount, settle, *, status="settled",
          currency="EUR", flexibility="fixed", minimum=None, event_date=None):
    return {
        "event_id": eid, "user_id": USER, "event_type": "expense",
        "description": desc, "category": category, "direction": direction,
        "amount": amount, "currency": currency,
        "event_date": pd.Timestamp(event_date or settle),
        "settlement_date": pd.Timestamp(settle), "status": status,
        "linked_event_id": None, "flexibility": flexibility,
        "minimum_allowed_amount": minimum,
    }


def series(prefix, desc, category, direction, amount, *, first, step_days, count,
           status="settled", currency="EUR", flexibility="fixed"):
    """A run of `count` payments every `step_days` days, ending before `first`."""
    out = []
    for i in range(count):
        when = pd.Timestamp(first) + pd.Timedelta(days=step_days * i)
        out.append(event(f"{prefix}{i}", desc, category, direction, amount, when,
                         status=status, currency=currency, flexibility=flexibility))
    return out


def dataset(events, *, balance=10_000.0, minimum=1_000.0, home="EUR",
            methods=("full_payment",), max_inst=None, rates=None,
            protect=(), reduce=(), stop=()):
    ev = pd.DataFrame(events, columns=EVENT_COLUMNS)
    ev["event_date"] = pd.to_datetime(ev.event_date)
    ev["settlement_date"] = pd.to_datetime(ev.settlement_date)

    profile = pd.DataFrame([{
        "user_id": USER, "home_currency": home,
        "current_available_balance": balance, "minimum_balance_to_keep": minimum,
        "financial_priorities": [],
        "expense_categories_to_protect": list(protect),
        "expense_categories_user_is_willing_to_reduce": list(reduce),
        "expense_categories_user_is_willing_to_stop": list(stop),
        "payment_methods_user_will_consider": list(methods),
        "max_installment_months": max_inst,
    }]).set_index("user_id", drop=False)

    requests = pd.DataFrame([{
        "request_id": "r1", "user_id": USER, "request_date": RD,
        "request_type": "purchase", "requested_amount": 1_000.0,
        "desired_completion_date": RD + pd.Timedelta(days=60),
        "allows_partial_payment": False, "request_text": "",
    }])

    if rates is None:
        rates = pd.DataFrame(
            [{"rate_date": pd.Timestamp("2025-01-15"), "from_currency": "USD",
              "to_currency": "EUR", "rate": 0.5}])
    rates["rate_date"] = pd.to_datetime(rates["rate_date"])

    empty_opts = pd.DataFrame(columns=[
        "payment_option_id", "request_id", "payment_method", "payment_amount",
        "number_of_payments", "first_payment_date", "payment_frequency_days",
        "financing_fee", "total_payable_amount"])
    empty_msgs = pd.DataFrame(columns=[
        "message_id", "user_id", "request_id", "related_event_id", "sent_at",
        "source_type", "message_text"])
    empty_imgs = pd.DataFrame(columns=["image_id", "user_id", "request_id", "related_event_id"])

    return Dataset(requests, requests.copy(), profile, ev, empty_opts,
                   empty_msgs, empty_imgs, rates)


def fx_table(rows=None):
    if rows is None:
        rows = [("2025-01-15", "USD", "EUR", 0.5)]
    df = pd.DataFrame(rows, columns=["rate_date", "from_currency", "to_currency", "rate"])
    df["rate_date"] = pd.to_datetime(df.rate_date)
    return FX.FxTable(df)
