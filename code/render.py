"""Stage 5: formatting and explanation text.

No LLM here. The 25 labelled explanations collapse to 12 templates whose choice
is fully determined by the decision, and the flexible-expense phrases are just
the event description lowercased (33 distinct across 4,204 flexible rows).
"""
from __future__ import annotations

import pandas as pd

from decide import Decision
from formatting import fmt_money, fmt_plan_amount, fmt_safe_amount
from state import FinancialState

def fmt_date(when: pd.Timestamp) -> str:
    """'15 November 2019' - no zero padding, matching the samples."""
    return f"{when.day} {when.strftime('%B %Y')}"


def format_plan(payments: list[tuple[pd.Timestamp, float]]) -> str:
    if not payments:
        return "none"
    return "|".join(f"{d.strftime('%Y-%m-%d')}:{fmt_plan_amount(a)}" for d, a in payments)


def _event_name(state: FinancialState, event_id: str) -> str:
    """The event description, lowercased. 33 distinct across all flexible rows."""
    for series in state.recurring:
        if series.event_id == event_id:
            return series.description.lower()
    described = state.description_by_event.get(event_id)
    return described.lower() if described else "flexible expense"


def _change_phrases(
    changes: list[tuple[str, str, float | None]], state: FinancialState, currency: str
) -> str:
    parts = []
    for action, event_id, amount in changes:
        name = _event_name(state, event_id)
        if action == "stop":
            parts.append(f"stop the {name}")
        else:
            parts.append(f"reduce the {name} to {fmt_money(amount, currency)}")
    if len(parts) == 1:
        joined = parts[0]
    elif len(parts) == 2:
        joined = " and ".join(parts)
    else:
        joined = ", ".join(parts[:-1]) + " and " + parts[-1]
    return joined[0].upper() + joined[1:]


def explain(decision: Decision, state: FinancialState, request, currency: str,
            profile=None) -> str:
    cur = currency
    minimum = fmt_money(state.minimum_balance, cur)
    requested = float(request.requested_amount)
    method = decision.recommended_payment_method

    if method == "full_payment" and decision.affordability_status == "affordable_now":
        return (
            f"Pay {fmt_money(requested, cur)} today. "
            f"This leaves at least {minimum} available over the next 90 days."
        )

    if method == "full_payment":  # affordable_with_plan, via spending changes
        phrases = _change_phrases(decision.changes or [], state, cur)
        return (
            f"{phrases}, then pay {fmt_money(requested, cur)} today. "
            f"This leaves at least {minimum} available."
        )

    if method == "installments":
        return (
            f"Use {decision.n_installments} installments of "
            f"{fmt_money(decision.installment_amount, cur)}, starting "
            f"{fmt_date(decision.payments[0][0])}. This leaves at least {minimum} available."
        )

    if method == "partial_payment":
        first, second = decision.payments
        return (
            f"Pay {fmt_money(first[1], cur)} today and the remaining "
            f"{fmt_money(second[1], cur)} on {fmt_date(second[0])}. "
            f"This completes the full request and keeps the {minimum} minimum protected."
        )

    if method == "wait":
        when = decision.payments[0][0]
        return (
            f"Pay {fmt_money(requested, cur)} in full on {fmt_date(when)}. "
            f"Paying earlier would take the balance below the {minimum} minimum."
        )

    # not_recommended has two variants. The "Although X is available today" form
    # appears exactly when partial payment was the user's ONLY route and the
    # request allowed it, so only capacity failed. Verified against all 7
    # not_affordable samples. This choice belongs here with the other templates,
    # not in the orchestration layer.
    partial_was_the_only_route = (
        profile is not None
        and list(profile.payment_methods_user_will_consider) == ["partial_payment"]
        and bool(request.allows_partial_payment)
    )
    if partial_was_the_only_route:
        return (
            f"Do not proceed with the {fmt_money(float(request.requested_amount), cur)} request. "
            f"Although {fmt_money(decision.amount_safe_to_pay, cur)} is available today, "
            f"the full amount cannot be completed safely within 90 days."
        )
    return (
        f"Do not make this payment by {fmt_date(request.desired_completion_date)}. "
        f"None of the available options keeps the {minimum} minimum protected."
    )
