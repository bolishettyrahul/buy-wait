"""Stage 4b: choose flexible spending changes that make a payment safe.

Selection, not optimisation: `reduce_to` always targets the event's
minimum_allowed_amount (verified against both labelled samples), so the only
decision is which <=3 permitted events to touch. Feasibility is decided by
re-running the forecast, never by gap arithmetic - a stopped subscription only
helps if it would have fallen before the trough.
"""
from __future__ import annotations

from itertools import combinations

import pandas as pd

import forecast as F
from formatting import fmt_plan_amount
from state import FinancialState

MAX_CHANGES = 3


def _candidates(state: FinancialState, profile) -> list[tuple[str, str, float | None]]:
    """Legal (action, event_id, new_amount) triples for this user."""
    may_stop = set(profile.expense_categories_user_is_willing_to_stop)
    may_reduce = set(profile.expense_categories_user_is_willing_to_reduce)
    protected = set(profile.expense_categories_to_protect)

    out: list[tuple[str, str, float | None]] = []
    seen: set[str] = set()

    for series in state.flexible:
        if series.category in protected:
            continue
        seen.add(series.event_id)
        if series.flexibility in ("stoppable", "reducible_or_stoppable") and series.category in may_stop:
            out.append(("stop", series.event_id, None))
        if (
            series.flexibility in ("reducible", "reducible_or_stoppable")
            and series.category in may_reduce
            and series.minimum_allowed_amount is not None
        ):
            out.append(("reduce_to", series.event_id, series.minimum_allowed_amount))

    # Leak D: non-recurring flexible expenses (e.g. event_989)
    for eid, (cat, flex, amt, min_amt, desc) in state.flexible_events.items():
        if eid in seen or cat in protected:
            continue
        if flex in ("stoppable", "reducible_or_stoppable") and cat in may_stop:
            out.append(("stop", eid, None))
        if (
            flex in ("reducible", "reducible_or_stoppable")
            and cat in may_reduce
            and min_amt is not None
        ):
            out.append(("reduce_to", eid, min_amt))

    return out


def find_changes(
    state: FinancialState,
    profile,
    payments: list[tuple[pd.Timestamp, float]],
) -> list[tuple[str, str, float | None]] | None:
    """Smallest change set that makes `payments` safe, or None.

    Ordered by fewest changes, then smallest total disruption, then event_id,
    so the result is deterministic.
    """
    pool = _candidates(state, profile)
    if not pool:
        return None

    def disruption(choice: tuple[str, str, float | None]) -> float:
        eid = choice[1]
        series = next((s for s in state.recurring if s.event_id == eid), None)
        if series is not None:
            amt = series.amount
        elif eid in state.flexible_events:
            amt = state.flexible_events[eid][2]
        else:
            amt = 0.0
        return amt if choice[0] == "stop" else amt - (choice[2] or 0.0)

    for size in range(1, MAX_CHANGES + 1):
        best = None
        for combo in combinations(pool, size):
            # Stop and reduce must reference different events.
            if len({c[1] for c in combo}) != size:
                continue
            stopped = {c[1] for c in combo if c[0] == "stop"}
            reduced = {c[1]: c[2] for c in combo if c[0] == "reduce_to"}
            curve = F.build_curve(state, stopped=stopped, reduced=reduced, extra_payments=payments)
            if curve.trough() >= state.minimum_balance - F.TOL:
                key = (sum(disruption(c) for c in combo), tuple(sorted(c[1] for c in combo)))
                if best is None or key < best[0]:
                    best = (key, list(combo))
        if best:
            return sorted(best[1], key=lambda c: c[1])
    return None


def format_changes(changes: list[tuple[str, str, float | None]] | None) -> str:
    if not changes:
        return "none"
    parts = []
    for action, event_id, amount in changes:
        if action == "stop":
            parts.append(f"stop:{event_id}")
        else:
            parts.append(f"reduce_to:{event_id}:{fmt_plan_amount(amount)}")
    return "|".join(parts)



