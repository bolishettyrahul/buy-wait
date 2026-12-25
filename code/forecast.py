"""Stage 3: daily balance curve and the trough queries the decision layer needs.

Paying X on day d translates the curve from d onward down by X, so the largest
safe payment on the request date is simply trough - minimum_balance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from io_layer import TOL
from state import FinancialState, Recurring

# Variable spending starts the day AFTER the request date so the day-0 balance is
# exactly current_available_balance. Confirmed against the samples in Phase 2.
VARIABLE_STARTS_NEXT_DAY = True




@dataclass
class Curve:
    dates: pd.DatetimeIndex
    balance: np.ndarray

    def trough(self) -> float:
        return float(self.balance.min())

    def trough_date(self) -> pd.Timestamp:
        """The date the trough falls on - a first-class quantity in diagnostics."""
        return self.dates[int(self.balance.argmin())]


def build_curve(
    state: FinancialState,
    *,
    stopped: set[str] | None = None,
    reduced: dict[str, float] | None = None,
    extra_payments: list[tuple[pd.Timestamp, float]] | None = None,
) -> Curve:
    """Project the daily balance.

    `stopped` / `reduced` apply candidate spending changes; `extra_payments`
    applies a candidate payment plan. Both are counterfactuals, which is why the
    curve is rebuilt rather than adjusted arithmetically - a stopped
    subscription only helps if it would have fallen before the trough.
    """
    stopped = stopped or set()
    reduced = reduced or {}
    dates = pd.date_range(state.request_date, state.horizon_end, freq="D")
    delta = pd.Series(0.0, index=dates)

    for when, signed, _ in state.explicit:
        if state.request_date <= when <= state.horizon_end:
            delta[when] += signed

    for series in state.recurring:
        amount = _effective_amount(series, stopped, reduced)
        if amount == 0.0:
            continue
        signed = -amount if series.direction == "debit" else amount
        for when in series.occurrences(state.request_date, state.horizon_end):
            # An explicit row already carries this economic event (see
            # state._reconcile_duplicates); counting the projection too would
            # double it.
            if (series.event_id, when.normalize()) in state.suppressed_occurrences:
                continue
            delta[when] += signed

    if state.variable_daily:
        start = 1 if VARIABLE_STARTS_NEXT_DAY else 0
        per_day = sum(state.variable_daily.values())
        if per_day:
            delta.iloc[start:] -= per_day

    # Flexible commitments the cadence detector rejected. state.flexible_events
    # now holds ONLY events that are not already projected as a series, so this
    # credit fires once - it used to double-count at exactly 2x whenever the
    # event was also recurring (leak_test.py L11-L12).
    #
    # The dataset's own labels justify the credit: request_11's ground truth is
    # `reduce_to:event_989:665950` on a SETTLED dining row dated before its
    # request, so the generator treats a flexible historical expense as an
    # ongoing commitment the user can lower. Booking the saving at request_date
    # is the conservative placement - it is the earliest the user could act.
    for eid in stopped:
        if eid in state.flexible_events:
            delta[state.request_date] += state.flexible_events[eid][2]
    for eid, new_amount in reduced.items():
        if eid in state.flexible_events:
            delta[state.request_date] += max(
                0.0, state.flexible_events[eid][2] - new_amount)

    for when, amount in extra_payments or []:
        if state.request_date <= when <= state.horizon_end:
            delta[when] -= amount

    return Curve(dates, (state.opening_balance + delta.cumsum()).to_numpy())


def _effective_amount(series: Recurring, stopped: set[str], reduced: dict[str, float]) -> float:
    if series.event_id in stopped:
        return 0.0
    if series.event_id in reduced:
        return reduced[series.event_id]
    return series.amount


def safe_amount_today(state: FinancialState, curve: Curve, requested: float) -> float:
    """Largest amount payable on request_date without breaching the minimum."""
    headroom = curve.trough() - state.minimum_balance
    return float(min(max(headroom, 0.0), requested))


def earliest_full_payment_date(
    state: FinancialState, curve: Curve, requested: float, until: pd.Timestamp | None = None
) -> pd.Timestamp | None:
    """First date the full amount can be paid as one payment and stay safe.

    Preference-blind by design: the spec says this field measures financial
    capacity independently of which methods the user will consider.
    """
    if until is not None:
        for i, when in enumerate(curve.dates):
            if when > until:
                break
            mask = (curve.dates >= when) & (curve.dates <= until)
            if float(curve.balance[mask].min()) - requested >= state.minimum_balance:
                return when
    for i, when in enumerate(curve.dates):
        # Paying on `when` lowers every later day by `requested`.
        if float(curve.balance[i:].min()) - requested >= state.minimum_balance:
            return when
    return None

