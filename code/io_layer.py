"""Typed loading of the dataset.

Every other module receives data through here, so date and numeric coercion
happens exactly once.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATASET = Path(__file__).resolve().parent.parent / "dataset"

# Cash-state rules (problem_statement "90-Day Safety Check").
# Cancelled, failed and unrealized never touch cash.
CASH_STATUSES = {"settled", "pending", "scheduled"}

# Essential spending that varies run to run; forecast as a per-user monthly rate
# rather than by replaying individual rows.
VARIABLE_CATEGORIES = {"groceries", "transport", "dining"}

FLEXIBLE = {"reducible", "stoppable", "reducible_or_stoppable"}

# Home-currency comparison tolerance. Defined once: the decision layer, the
# forecaster and the invariant gate must agree, or decide() can emit a plan that
# verify() then rejects, with both files looking locally correct.
TOL = 0.01


@dataclass(frozen=True)
class Dataset:
    requests: pd.DataFrame
    samples: pd.DataFrame
    profiles: pd.DataFrame
    events: pd.DataFrame
    options: pd.DataFrame
    messages: pd.DataFrame
    images: pd.DataFrame
    rates: pd.DataFrame

    def profile(self, user_id: str) -> pd.Series:
        return self.profiles.loc[user_id]

    def user_events(self, user_id: str) -> pd.DataFrame:
        return self.events[self.events.user_id == user_id]

    def request_options(self, request_id: str) -> pd.DataFrame:
        return self.options[self.options.request_id == request_id]


def _split(value) -> list[str]:
    """Pipe-delimited profile columns; blank means empty, never [''] ."""
    if pd.isna(value) or not str(value).strip():
        return []
    return [p.strip() for p in str(value).split("|") if p.strip()]


def load(dataset_dir: Path | None = None) -> Dataset:
    d = Path(dataset_dir) if dataset_dir else DATASET

    requests = pd.read_csv(d / "requests.csv")
    samples = pd.read_csv(d / "sample_requests.csv")
    for frame in (requests, samples):
        frame["request_date"] = pd.to_datetime(frame["request_date"])
        frame["desired_completion_date"] = pd.to_datetime(frame["desired_completion_date"])
        # CSV gives the strings "True"/"False"; normalise to real bools.
        frame["allows_partial_payment"] = (
            frame["allows_partial_payment"].astype(str).str.strip().str.lower() == "true"
        )

    profiles = pd.read_csv(d / "financial_profiles.csv")
    for col in (
        "financial_priorities",
        "expense_categories_to_protect",
        "expense_categories_user_is_willing_to_reduce",
        "expense_categories_user_is_willing_to_stop",
        "payment_methods_user_will_consider",
    ):
        profiles[col] = profiles[col].apply(_split)
    profiles = profiles.set_index("user_id", drop=False)

    events = pd.read_csv(d / "financial_events.csv")
    events["event_date"] = pd.to_datetime(events["event_date"])
    events["settlement_date"] = pd.to_datetime(events["settlement_date"])

    options = pd.read_csv(d / "request_payment_options.csv")
    options["first_payment_date"] = pd.to_datetime(options["first_payment_date"])

    messages = pd.read_csv(d / "messages.csv")
    messages["sent_at"] = pd.to_datetime(messages["sent_at"], format="mixed", utc=True)

    images = pd.read_csv(d / "images.csv")

    rates = pd.read_csv(d / "exchange_rates.csv")
    rates["rate_date"] = pd.to_datetime(rates["rate_date"])

    return Dataset(requests, samples, profiles, events, options, messages, images, rates)
