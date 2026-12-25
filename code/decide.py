"""Stage 4: turn a forecast into the six decision fields.

The label mapping is a closed table recovered from the 25 labelled samples; see
plan.md section 1.4. Three fields answer three different counterfactuals:
  amount_safe_to_pay  - before any spending changes
  payment_plan        - after them
  earliest_date       - ignores both changes and method preferences
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import changes as C
import forecast as F
from io_layer import TOL
from state import FinancialState



# The spec states outright that earliest_date_for_full_payment "measures financial
# capacity independently of the user's payment-method preferences", so it stays
# populated even when preference leaves no viable method. Affects <=16 eval rows;
# see plan.md section 7.4.
INCLUDE_CAPACITY_DATE_WHEN_NOT_AFFORDABLE = True


@dataclass
class Candidate:
    method: str
    status: str
    payments: list[tuple[pd.Timestamp, float]]
    changes: list[tuple[str, str, float | None]] | None
    total_paid: float
    option_id: str | None = None
    completes_by_deadline: bool = True

    def rank_key(self) -> tuple:
        # Spec ranking order, lowest-is-best on every component.
        return (
            0 if self.completes_by_deadline else 1,
            1 if self.changes else 0,
            self.total_paid,
            self.payments[0][0] if self.payments else pd.Timestamp.max,
            len(self.payments),
            self.option_id or "",
        )


@dataclass
class Decision:
    amount_safe_to_pay: float
    affordability_status: str
    recommended_payment_method: str
    payments: list[tuple[pd.Timestamp, float]]
    earliest_date: pd.Timestamp | None
    changes: list[tuple[str, str, float | None]] | None
    n_installments: int = 0
    installment_amount: float = 0.0


def _plan_is_safe(
    state: FinancialState,
    payments: list[tuple[pd.Timestamp, float]],
    until: pd.Timestamp | None = None,
) -> bool:
    c = F.build_curve(state, extra_payments=payments)
    if until is not None:
        mask = c.dates <= until
        return float(c.balance[mask].min()) >= state.minimum_balance - TOL
    return c.trough() >= state.minimum_balance - TOL


def decide(
    state: FinancialState,
    request,
    profile,
    options: pd.DataFrame,
    *,
    override_safe: float | None = None,
    override_earliest: pd.Timestamp | None = None,
    plan_safe_override=None,
) -> Decision:
    """Map a forecast onto the six decision fields.

    The overrides exist for the policy oracle (evaluation/oracle_test.py).
    Plan safety is re-derived from the CURVE, so injecting safe/earliest alone
    still leaves an installment branch reading a wrong-shaped forecast.
    plan_safe_override closes that gap: given which plans are genuinely safe, does
    the ranking still pick the right one? Production never sets any of them.
    """
    requested = float(request.requested_amount)
    rd = request.request_date
    dcd = request.desired_completion_date
    methods = set(profile.payment_methods_user_will_consider)
    max_inst = profile.max_installment_months

    def plan_ok(payments) -> bool:
        if plan_safe_override is not None:
            verdict = plan_safe_override(payments)
            if verdict is not None:
                return verdict
        until = max(dcd, max(p[0] for p in payments)) if payments and dcd is not None else None
        return _plan_is_safe(state, payments, until=until)

    base = F.build_curve(state)
    safe = (F.safe_amount_today(state, base, requested)
            if override_safe is None else float(override_safe))
    earliest = (override_earliest if override_earliest is not None
                else F.earliest_full_payment_date(state, base, requested, until=dcd))


    candidates: list[Candidate] = []

    # --- full payment today ---------------------------------------------------
    if "full_payment" in methods:
        today = [(rd, requested)]
        if plan_ok(today):
            candidates.append(
                Candidate("full_payment", "affordable_now", today, None, requested,
                          completes_by_deadline=rd <= dcd)
            )
        else:
            chg = C.find_changes(state, profile, today)
            if chg:
                candidates.append(
                    Candidate("full_payment", "affordable_with_plan", today, chg, requested,
                              completes_by_deadline=rd <= dcd)
                )
            if earliest is not None and earliest <= dcd:
                candidates.append(
                    Candidate("wait", "affordable_later", [(earliest, requested)], None, requested)
                )

    # --- installments ---------------------------------------------------------
    if "installments" in methods and not pd.isna(max_inst):
        for opt in options[options.payment_method == "installments"].itertuples():
            n = int(opt.number_of_payments)
            if n > float(max_inst):
                continue
            freq = 0 if pd.isna(opt.payment_frequency_days) else int(opt.payment_frequency_days)
            dates = [opt.first_payment_date + pd.Timedelta(days=freq * i) for i in range(n)]
            if dates[-1] > dcd:
                continue
            plan = [(d, float(opt.payment_amount)) for d in dates]
            if plan_ok(plan):
                candidates.append(
                    Candidate("installments", "affordable_with_plan", plan, None,
                              float(opt.total_payable_amount), opt.payment_option_id)
                )

    # --- partial payment ------------------------------------------------------
    if (
        "partial_payment" in methods
        and bool(request.allows_partial_payment)
        and TOL < safe < requested - TOL
        and earliest is not None
        and earliest <= dcd
    ):
        plan = [(rd, safe), (earliest, requested - safe)]
        if plan_ok(plan):
            candidates.append(
                Candidate("partial_payment", "affordable_with_plan", plan, None, requested)
            )

    if not candidates:
        keep = INCLUDE_CAPACITY_DATE_WHEN_NOT_AFFORDABLE
        return Decision(safe, "not_affordable", "not_recommended", [],
                        earliest if keep else None, None)

    best = min(candidates, key=Candidate.rank_key)
    n_inst = len(best.payments) if best.method == "installments" else 0
    return Decision(
        amount_safe_to_pay=safe,
        affordability_status=best.status,
        recommended_payment_method=best.method,
        payments=best.payments,
        earliest_date=rd if best.status == "affordable_now" else earliest,
        changes=best.changes,
        n_installments=n_inst,
        installment_amount=best.payments[0][1] if n_inst else 0.0,
    )
