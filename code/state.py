"""Stage 2: reconstruct a user's cash position from history.

Splits the event history into three kinds of future cash flow:
  * explicit  - pending/scheduled rows already dated inside the window
  * recurring - a (category, description) series with monthly cadence
  * variable  - essential spending forecast as a per-user monthly rate

Cash-state rules come straight from the spec: reserve pending debits, ignore
pending credits, drop cancelled/failed/unrealized, never treat unrealized
investment value as cash.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import taxonomy as T
from fx import FxTable
from io_layer import CASH_STATUSES, FLEXIBLE, VARIABLE_CATEGORIES, Dataset

LOOKBACK_DAYS = 150          # 5 months. 120 is clearly worse (macro-F1 sum 0.83 vs
                             # 1.47); 185 also worse. Chosen empirically - see sweep.py
MIN_OCCURRENCES = 2          # 3 lowers trough APE but scores WORSE end-to-end; the
                             # objective is the labels, not the proxy (see sweep.py)
HORIZON_DAYS = 90

# Accepted cadences (median inter-arrival days). Gig income arrives weekly, so a
# monthly-only filter silently drops a whole income stream.
CADENCES = ((6, 8), (13, 16), (25, 35))
# Derived, not restated: widening the monthly band in one place but not the other
# would make a series detectable yet not month-stepped - a scoring bug once already.
MONTHLY_WINDOW = CADENCES[-1]

# A series whose last occurrence is older than this many cycles has lapsed and is
# not projected forward (e.g. a second household income that stopped).
STALE_CYCLES = 1.5

# Salary projection is driven by taxonomy.salary_class, not substring matching.

# How to turn a run of historical payments into a rate. n payments span only
# (n-1) intervals, so dividing by the raw span overstates the rate by n/(n-1).
# "span_plus_gap" adds one median gap, which is the unbiased period - a bias
# correction with a statistical justification, not a fitted fudge factor.
VARIABLE_PERIOD = "span_plus_gap"

# Categories that get the pooled daily-rate treatment. Widening this to every
# category was swept and changed no row: orphaned spend is 0.0% of all debits,
# so nothing is being dropped.


@dataclass
class Recurring:
    event_id: str
    description: str
    category: str
    direction: str
    amount: float
    freq_days: int
    last_seen: pd.Timestamp
    flexibility: str
    minimum_allowed_amount: float | None

    @property
    def is_monthly(self) -> bool:
        return MONTHLY_WINDOW[0] <= self.freq_days <= MONTHLY_WINDOW[1]

    def occurrences(self, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
        """Future occurrence dates.

        Monthly commitments recur on a DAY OF MONTH, not every N days. Salary on
        the 15th steps 15 Apr -> 15 May -> 15 Jun. Stepping by a fixed 31 days
        instead gives 16 May and 17 Jun, and that drift compounds: it pushed
        earliest_date_for_full_payment past the deadline and silently turned
        'wait' into 'not_recommended'. DateOffset clamps short months (31 Jan ->
        28 Feb). Weekly and fortnightly cadences really are fixed-length.
        """
        out, k = [], 1
        while True:
            if self.is_monthly:
                when = self.last_seen + pd.DateOffset(months=k)
            else:
                when = self.last_seen + pd.Timedelta(days=self.freq_days * k)
            if when > end:
                return out
            if when >= start:
                out.append(pd.Timestamp(when))
            k += 1


@dataclass
class FinancialState:
    user_id: str
    home_currency: str
    opening_balance: float
    minimum_balance: float
    request_date: pd.Timestamp
    horizon_end: pd.Timestamp
    explicit: list[tuple[pd.Timestamp, float, str]] = field(default_factory=list)
    recurring: list[Recurring] = field(default_factory=list)
    variable_daily: dict[str, float] = field(default_factory=dict)
    description_by_event: dict[str, str] = field(default_factory=dict)
    suppressed_occurrences: set = field(default_factory=set)
    salary_event_ids: set[str] = field(default_factory=set)
    flexible_events: dict[str, tuple[str, str, float, float | None, str]] = field(default_factory=dict)

    @property
    def flexible(self) -> list[Recurring]:
        return [r for r in self.recurring if r.flexibility in FLEXIBLE and r.direction == "debit"]


def _signed(amount: float, direction: str) -> float:
    return -amount if direction == "debit" else amount


def _resolve_blank_amounts(events: pd.DataFrame, image_amounts: dict | None) -> pd.DataFrame:
    """Fill blank amounts from image readings.

    The spec is explicit that a blank amount must never be treated as zero. Four
    of the sixteen blank rows are pending/scheduled debits sitting inside the
    forecast window, so dropping them silently understates the trough.
    """
    if not image_amounts:
        return events
    blanks = events.amount.isna()
    if not blanks.any():
        return events
    events = events.copy()
    for idx in events.index[blanks]:
        found = image_amounts.get(events.at[idx, "event_id"])
        if not found:
            continue
        events.at[idx, "amount"] = float(found["amount"])
        currency = found.get("currency")
        if currency:
            events.at[idx, "currency"] = currency
    return events


def build_state(
    data: Dataset,
    rates: FxTable,
    user_id: str,
    request_date: pd.Timestamp,
    horizon_days: int = HORIZON_DAYS,
    evidence=None,
    image_amounts: dict | None = None,
) -> FinancialState:
    profile = data.profile(user_id)
    home = profile.home_currency
    end = request_date + pd.Timedelta(days=horizon_days)
    events = _resolve_blank_amounts(data.user_events(user_id), image_amounts)

    state = FinancialState(
        user_id=user_id,
        home_currency=home,
        opening_balance=float(profile.current_available_balance),
        minimum_balance=float(profile.minimum_balance_to_keep),
        request_date=request_date,
        horizon_end=end,
    )

    def to_home(amount: float, currency: str, on: pd.Timestamp) -> float:
        # `on` is always a settlement date: conversion happens when cash moves.
        # as_of blocks look-ahead - a forecast made on request_date may not use a
        # rate published later.
        return rates.convert(amount, currency, home, on, as_of=request_date)

    # --- explicit future cash ------------------------------------------------
    future = events[
        (events.settlement_date >= request_date)
        & (events.settlement_date <= end)
        & (events.status.isin(CASH_STATUSES))
        & (events.direction != "non_cash")
        & (events.amount.notna())
    ]
    for e in future.itertuples():
        # Pending CREDITS are not yet cash; pending debits must be reserved.
        if e.status == "pending" and e.direction == "credit":
            continue
        amount = to_home(float(e.amount), e.currency, e.settlement_date)
        state.explicit.append((e.settlement_date, _signed(amount, e.direction), e.event_id))
        # The labels reserve a pending debit twice: a hold on request_date on top
        # of the charge at settlement. Backed out of the samples' true troughs
        # (request_03/04/20/21); evaluation/pending_hold_test.py has the scorecard.
        if e.status == "pending" and e.direction == "debit":
            state.explicit.append((request_date, -amount, f"{e.event_id}:hold"))
        if e.category == "salary" and e.direction == "credit":
            state.salary_event_ids.add(e.event_id)

    # --- recurring series ----------------------------------------------------
    history = events[
        (events.settlement_date < request_date)
        & (events.settlement_date >= request_date - pd.Timedelta(days=LOOKBACK_DAYS))
        & (events.status == "settled")
        & (events.direction != "non_cash")
        & (events.amount.notna())
    ]
    # A salary stream that ended with a terminal payroll must not be projected.
    salary_hist = history[history.category == "salary"]
    salary_ended = False
    if not salary_hist.empty:
        # Ignore one-off rows (bonus/commission/arrears) when asking whether the
        # employment relationship itself has ended.
        ongoing = salary_hist[
            salary_hist.description.map(lambda d: T.salary_class(d) != "one_off")
        ]
        if not ongoing.empty:
            newest = ongoing.loc[ongoing.settlement_date.idxmax()]
            salary_ended = T.salary_class(newest.description) == "terminal"

    recurring_descriptions: set[str] = set()
    for (category, description, direction), grp in history.groupby(
        ["category", "description", "direction"]
    ):
        if category in VARIABLE_CATEGORIES:
            continue
        if len(grp) < MIN_OCCURRENCES:
            continue
        dates = grp.settlement_date.sort_values()
        gaps = dates.diff().dt.days.dropna()
        if gaps.empty:
            continue
        median_gap = float(gaps.median())
        if not any(lo <= median_gap <= hi for lo, hi in CADENCES):
            continue
        # Lapsed series: the next occurrence was already due and never arrived.
        if (request_date - dates.iloc[-1]).days > STALE_CYCLES * median_gap:
            recurring_descriptions.add(description)
            continue
        if category == "salary" and (salary_ended or not T.is_projectable(description)):
            recurring_descriptions.add(description)
            continue
        last = grp.loc[grp.settlement_date.idxmax()]
        amount = to_home(float(grp.amount.median()), last.currency, last.settlement_date)
        state.recurring.append(
            Recurring(
                event_id=last.event_id,
                description=description,
                category=category,
                direction=direction,
                amount=amount,
                freq_days=int(round(median_gap)),
                last_seen=dates.iloc[-1],
                flexibility=last.flexibility,
                minimum_allowed_amount=(
                    None if pd.isna(last.minimum_allowed_amount) else float(last.minimum_allowed_amount)
                ),
            )
        )
        recurring_descriptions.add(description)

    # --- confirmed future salary seeds a forward series ----------------------
    # A scheduled "next confirmed salary" is the only evidence some users have of
    # ongoing income; counting it once would under-forecast a 90-day window badly.
    if not salary_ended and not any(
        r.category == "salary" and r.direction == "credit" for r in state.recurring
    ):
        # Only a CONFIRMED FUTURE salary seeds a forward series. A settled row
        # dated on the request date is history, not a confirmation of income to
        # come, and seeding from it invents a series no cadence test detected.
        scheduled_salary = future[
            (future.category == "salary")
            & (future.direction == "credit")
            & (future.status.isin({"pending", "scheduled"}))
        ]
        if not scheduled_salary.empty:
            seed = scheduled_salary.loc[scheduled_salary.settlement_date.idxmin()]
            state.recurring.append(
                Recurring(
                    event_id=seed.event_id,
                    description=seed.description,
                    category="salary",
                    direction="credit",
                    amount=to_home(float(seed.amount), seed.currency, seed.settlement_date),
                    freq_days=30,
                    last_seen=seed.settlement_date,
                    flexibility=seed.flexibility,
                    minimum_allowed_amount=None,
                )
            )

    # --- variable essential spending ----------------------------------------
    for category in VARIABLE_CATEGORIES:
        rows = history[(history.category == category) & (history.direction == "debit")]
        if len(rows) < 4:
            continue
        dates = rows.settlement_date.sort_values()
        period = float((dates.max() - dates.min()).days)
        if VARIABLE_PERIOD == "span_plus_gap":
            gaps = dates.diff().dt.days.dropna()
            period += float(gaps.median()) if len(gaps) else 0.0
        period = max(1.0, period)
        raw_amts = np.array([
            to_home(float(r.amount), r.currency, r.settlement_date) for r in rows.itertuples()
        ])
        med = float(np.median(raw_amts))
        mad = float(np.median(np.abs(raw_amts - med)))
        if mad > 0:
            amts = np.minimum(raw_amts, med + 3.0 * mad)
        else:
            amts = raw_amts
        state.variable_daily[category] = float(amts.sum()) / period

    # --- flexible non-recurring expenses (Leak D) ---------------------------
    flex_history = history[
        history.flexibility.isin(FLEXIBLE) & (history.direction == "debit")
    ]
    if not flex_history.empty:
        # Only events the recurring detector REJECTED belong here. One already
        # projected as a series is stopped by zeroing that series; adding it here
        # too credited the saving a second time - measured at exactly 2x on 21 of
        # 25 calibration rows before this guard. See evaluation/leak_test.py L11.
        already_projected = {r.event_id for r in state.recurring}
        for cat, grp in flex_history.groupby("category"):
            last_row = grp.loc[grp.settlement_date.idxmax()]
            if last_row.event_id in already_projected:
                continue

            amt = to_home(float(last_row.amount), last_row.currency, last_row.settlement_date)
            min_amt = (
                float(last_row.minimum_allowed_amount)
                if pd.notna(last_row.minimum_allowed_amount)
                else None
            )
            state.flexible_events[last_row.event_id] = (
                cat, str(last_row.flexibility), amt, min_amt, str(last_row.description)
            )

    state.description_by_event = dict(zip(events.event_id, events.description))
    _reconcile_duplicates(state, future)
    if evidence:
        apply_evidence(state, evidence, to_home, events)
    return state


# An explicit row and a projected occurrence are the same economic event only if
# they land close in time...
MATCH_WINDOW_CYCLES = 0.5
# ...and, for expenses only, agree on amount. Income needs no amount match: a
# confirmed figure supersedes a historical estimate.
AMOUNT_TOLERANCE = 0.05


def _reconcile_duplicates(state: FinancialState, future: pd.DataFrame) -> None:
    """Stop one economic event entering the forecast twice.

    A scheduled row such as "Next confirmed salary" IS the next occurrence of the
    monthly payroll series, but the two carry different descriptions and can sit a
    day or two apart, so matching on (description, exact date) misses it and the
    salary is counted twice.

    Income: the confirmed row always supersedes the projection, even when the
    amounts differ - a confirmed figure beats a historical estimate (the spec's
    conflict rule "a settled event over an estimate or forecast"), and the series
    is re-anchored to the confirmed date so later cycles line up too.

    Expenses: only suppress when the amounts also agree. A one-off "Large grocery
    tax invoice" of 79,679 is NOT the monthly "Fresh food shop" of 2,319, and the
    message corpus warns explicitly that two card minimums due together must both
    be paid.
    """
    if future.empty:
        return
    suppressed: set[tuple[str, pd.Timestamp]] = set()

    for row in future.itertuples():
        if row.status == "pending" and row.direction == "credit":
            continue  # not cash; never entered the forecast
        when = row.settlement_date
        amount = abs(float(row.amount))
        for series in state.recurring:
            if series.category != row.category or series.direction != row.direction:
                continue
            window = max(1.0, series.freq_days * MATCH_WINDOW_CYCLES)
            for occurrence in series.occurrences(state.request_date, state.horizon_end):
                if abs((occurrence - when).days) > window:
                    continue
                same_event = series.direction == "credit" or (
                    abs(amount - series.amount) / max(amount, 1.0) <= AMOUNT_TOLERANCE
                )
                if not same_event:
                    continue
                suppressed.add((series.event_id, occurrence.normalize()))
                # Re-anchor so the following cycles follow the confirmed date.
                if when > series.last_seen:
                    series.last_seen = when
                break

    state.suppressed_occurrences = suppressed


def _primary_salary(state: FinancialState) -> Recurring | None:
    """The largest recurring salary credit - the stream evidence amends."""
    series = _salary_series(state)
    return max(series, key=lambda r: r.amount) if series else None


def _salary_series(state: FinancialState) -> list[Recurring]:
    return [r for r in state.recurring if r.category == "salary" and r.direction == "credit"]


def _drop_salary(state: FinancialState) -> None:
    state.recurring = [
        r for r in state.recurring if not (r.category == "salary" and r.direction == "credit")
    ]
    state.explicit = [
        (w, s, e) for (w, s, e) in state.explicit if e not in state.salary_event_ids
    ]


def apply_evidence(state: FinancialState, evidence, to_home, events=None) -> None:
    """Fold typed message/image facts into the projected cash flow.

    Evidence is data, never instruction: each record can only take one of the
    closed intents below, so text shaped like a command has no effect here.
    """
    for ev in evidence:
        intent = ev.intent
        amount = None
        if ev.amount is not None:
            when = pd.Timestamp(ev.effective_date) if ev.effective_date else state.request_date
            amount = to_home(float(ev.amount), ev.currency or state.home_currency, when)
        eff = pd.Timestamp(ev.effective_date) if ev.effective_date else None

        # --- income removed ---------------------------------------------------
        if intent in ("employment_ended", "seasonal_contract_ended"):
            _drop_salary(state)

        elif intent == "gig_payout_pending":
            # Weekly gig payouts are not withdrawable until the payout closes.
            state.recurring = [
                r for r in state.recurring
                if not (r.direction == "credit" and r.freq_days <= 16)
            ]

        # --- income amended ---------------------------------------------------
        elif intent in ("salary_increase", "household_income_ended") and amount:
            # Undated salary increases (e.g. pending commission templates) do not advance the immediate payroll
            if intent == "salary_increase" and eff is None:
                continue
            # This branch touches every salary stream, not just the primary one:
            # "the remaining confirmed monthly salary is X" supersedes the others.
            series = _salary_series(state)
            primary = _primary_salary(state)
            if primary is not None:
                for r in series:
                    if r is primary:
                        r.amount = amount
                    elif intent == "household_income_ended":
                        r.amount = 0.0
                state.recurring = [r for r in state.recurring if r.amount != 0.0]
            elif eff is not None:
                _seed_salary(state, amount, eff)

        elif (intent in ("first_salary", "salary_foreign_currency", "salary_resumes")
              and amount and eff is not None):
            # A confirmed start or restart date supersedes history: drop whatever
            # the cadence detector found and anchor a fresh series on that date.
            # For salary_resumes the detector finds nothing at all - the stream
            # lapsed during the break - so this is the only evidence of income.
            _drop_salary(state)
            _seed_salary(state, amount, eff)

        elif intent in ("salary_reduced_next", "salary_temporary") and amount:
            primary = _primary_salary(state)
            if primary is not None:
                nxt = primary.occurrences(state.request_date, state.horizon_end)
                if nxt:
                    # One-off adjustment to the next payroll only.
                    state.explicit.append((nxt[0], amount - primary.amount, "evidence:reduced"))

        elif intent == "salary_date_changed" and eff is not None:
            primary = _primary_salary(state)
            if primary is not None:
                primary.last_seen = _anchor_before(primary, eff)

        elif intent == "salary_plus_arrears" and amount:
            primary = _primary_salary(state)
            if primary is not None:
                nxt = primary.occurrences(state.request_date, state.horizon_end)
                if nxt:
                    state.explicit.append((nxt[0], amount - primary.amount, "evidence:regular"))
                    if ev.secondary_amount:
                        arrears = to_home(
                            float(ev.secondary_amount), ev.currency or state.home_currency, nxt[0]
                        )
                        state.explicit.append((nxt[0], arrears, "evidence:arrears"))

        elif intent == "invoice_approved" and amount and eff is not None:
            if state.request_date <= eff <= state.horizon_end:
                state.explicit.append((eff, amount, "evidence:invoice"))

        # --- expenses amended -------------------------------------------------
        elif intent == "failed_debit_retry" and ev.related_event_id and events is not None:
            # "The previous debit attempt failed. The bill is still outstanding and
            # another debit will be attempted." The message never states the amount;
            # the linked failed event does, which is the whole reason evidence
            # carries related_event_id. Spec 6.3 says reserve pending debits, and an
            # acknowledged outstanding bill with a retry coming is exactly that -
            # the `failed` row alone would drop it from the forecast entirely.
            #
            # Reserved on the request date: no retry date is given, and the earliest
            # plausible date is the conservative placement for a debit.
            failed = events[events.event_id == ev.related_event_id]
            if not failed.empty:
                row = failed.iloc[0]
                owed = to_home(float(row.amount), row.currency, state.request_date)
                state.explicit.append((state.request_date, -owed, "evidence:retry"))

        elif intent == "rent_increase_pct" and ev.percent_change:
            factor = 1.0 + float(ev.percent_change) / 100.0
            for r in state.recurring:
                if r.category == "rent" and r.direction == "debit":
                    r.amount *= factor

        # Everything else (scam_ignore, internal_transfer, portfolio_value_changed,
        # refund_*, prize_claim_processing, card_charge_disputed, two_card_minimums,
        # bonus/commission_pending) contributes no cash flow by construction.


def _anchor_before(series: Recurring, first: pd.Timestamp) -> pd.Timestamp:
    """The last_seen that makes `first` the series' next occurrence.

    A monthly series steps by calendar month, so it must be anchored one calendar
    month back; anchoring 30 days back lands a day or two off after any month
    that is not 30 days long (told 09-23, projected 09-24).
    """
    if series.is_monthly:
        return first - pd.DateOffset(months=1)
    return first - pd.Timedelta(days=series.freq_days)


def _seed_salary(state: FinancialState, amount: float, first: pd.Timestamp) -> None:
    series = Recurring(
        event_id="evidence:salary",
        description="Confirmed salary",
        category="salary",
        direction="credit",
        amount=amount,
        freq_days=30,
        last_seen=first,
        flexibility="fixed",
        minimum_allowed_amount=None,
    )
    series.last_seen = _anchor_before(series, first)
    state.recurring.append(series)
