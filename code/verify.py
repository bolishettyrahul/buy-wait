"""Hard invariant gate. Blocks writing output.csv on any violation.

Every rule here is stated in problem_statement.md or AGENTS.md section 6.2.
A violation is a loud failure naming the offending row, never a silent default.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from io_layer import FLEXIBLE, TOL, Dataset

COLUMNS = [
    "request_id",
    "amount_safe_to_pay",
    "affordability_status",
    "recommended_payment_method",
    "payment_plan",
    "earliest_date_for_full_payment",
    "spending_changes_needed",
    "decision_explanation",
]

STATUSES = {"affordable_now", "affordable_with_plan", "affordable_later", "not_affordable"}
METHODS = {"full_payment", "partial_payment", "installments", "wait", "not_recommended"}

# The status each method can carry (problem statement "Allowed values" and
# "Choosing Between Safe Plans"; plan.md section 1.4). affordable_now is "the
# full amount is safe today and the user accepts full_payment"; wait is for when
# full payment "becomes safe later"; installments and partial are plans.
LEGAL_PAIRS = {
    ("affordable_now", "full_payment"),
    ("affordable_with_plan", "full_payment"),
    ("affordable_with_plan", "installments"),
    ("affordable_with_plan", "partial_payment"),
    ("affordable_later", "wait"),
    ("not_affordable", "not_recommended"),
}




@dataclass
class Violation:
    request_id: str
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.request_id}] {self.rule}: {self.detail}"


def parse_plan(plan: str) -> list[tuple[pd.Timestamp, float]]:
    if plan is None or str(plan).strip() in ("", "none", "nan"):
        return []
    out = []
    for part in str(plan).split("|"):
        date_str, _, amount_str = part.partition(":")
        out.append((pd.Timestamp(date_str.strip()), float(amount_str)))
    return out


def parse_changes(changes: str) -> list[tuple[str, str, float | None]]:
    """-> [(action, event_id, new_amount|None)]"""
    if changes is None or str(changes).strip() in ("", "none", "nan"):
        return []
    out = []
    for part in str(changes).split("|"):
        bits = part.split(":")
        if bits[0] == "stop":
            out.append(("stop", bits[1], None))
        elif bits[0] == "reduce_to":
            out.append(("reduce_to", bits[1], float(bits[2])))
        else:
            out.append((bits[0], bits[1] if len(bits) > 1 else "", None))
    return out


def verify(output: pd.DataFrame, data: Dataset) -> list[Violation]:
    v: list[Violation] = []
    req = data.requests.set_index("request_id")

    if list(output.columns) != COLUMNS:
        v.append(Violation("<file>", "columns", f"got {list(output.columns)}"))
    missing = set(req.index) - set(output.request_id)
    extra = set(output.request_id) - set(req.index)
    if missing:
        v.append(Violation("<file>", "missing_rows", f"{len(missing)} e.g. {sorted(missing)[:3]}"))
    if extra:
        v.append(Violation("<file>", "unknown_rows", f"{len(extra)} e.g. {sorted(extra)[:3]}"))
    if output.request_id.duplicated().any():
        v.append(Violation("<file>", "duplicate_rows", "request_id repeated"))

    events = data.events.set_index("event_id")

    for row in output.itertuples():
        rid = row.request_id
        if rid not in req.index:
            continue
        r = req.loc[rid]
        requested = float(r.requested_amount)
        rd = r.request_date
        dcd = r.desired_completion_date
        profile = data.profile(r.user_id)

        safe = float(row.amount_safe_to_pay)
        status = str(row.affordability_status)
        method = str(row.recommended_payment_method)

        if status not in STATUSES:
            v.append(Violation(rid, "status_enum", status))
        if method not in METHODS:
            v.append(Violation(rid, "method_enum", method))
        if status in STATUSES and method in METHODS and (status, method) not in LEGAL_PAIRS:
            v.append(Violation(rid, "status_method_pair", f"{status} + {method}"))

        if not (-TOL <= safe <= requested + TOL):
            v.append(Violation(rid, "safe_bounds", f"{safe} not in [0, {requested}]"))

        plan = parse_plan(row.payment_plan)
        earliest = str(row.earliest_date_for_full_payment).strip()
        has_earliest = earliest not in ("", "nan", "NaT", "None")

        # chronology
        for a, b in zip(plan, plan[1:]):
            if b[0] < a[0]:
                v.append(Violation(rid, "plan_chronology", str(row.payment_plan)))
                break

        if method == "not_recommended":
            if plan:
                v.append(Violation(rid, "not_recommended_plan", "expected none"))
            if status != "not_affordable":
                v.append(Violation(rid, "not_recommended_status", status))
        else:
            if not plan:
                v.append(Violation(rid, "empty_plan", f"method={method}"))

        if status == "affordable_now":
            if not has_earliest or pd.Timestamp(earliest) != rd:
                v.append(Violation(rid, "affordable_now_earliest", f"{earliest} != {rd.date()}"))

        if method == "full_payment" and plan:
            total = sum(a for _, a in plan)
            if abs(total - requested) > TOL:
                v.append(Violation(rid, "full_payment_total", f"{total} != {requested}"))

        if method == "partial_payment":
            if status != "affordable_with_plan":
                v.append(Violation(rid, "partial_status", status))
            if not bool(r.allows_partial_payment):
                v.append(Violation(rid, "partial_not_allowed", "request forbids partial"))
            if "partial_payment" not in profile.payment_methods_user_will_consider:
                v.append(Violation(rid, "partial_not_accepted", "user rejects partial"))
            if not (TOL < safe < requested - TOL):
                v.append(Violation(rid, "partial_safe_range", f"{safe} vs {requested}"))
            if len(plan) != 2:
                v.append(Violation(rid, "partial_payment_count", f"{len(plan)} payments"))
            else:
                if plan[0][0] != rd:
                    v.append(Violation(rid, "partial_first_date", str(plan[0][0].date())))
                if abs(plan[0][1] - safe) > TOL:
                    v.append(Violation(rid, "partial_first_amount", f"{plan[0][1]} != {safe}"))
                if abs(sum(a for _, a in plan) - requested) > TOL:
                    v.append(Violation(rid, "partial_total", "does not sum to requested"))
                if has_earliest and plan[1][0] != pd.Timestamp(earliest):
                    v.append(Violation(rid, "partial_second_date", "!= earliest_date"))
                if plan[1][0] > dcd:
                    v.append(Violation(rid, "partial_after_deadline", str(plan[1][0].date())))

        if method == "installments":
            opts = data.request_options(rid)
            opts = opts[opts.payment_method == "installments"]
            if not _matches_any_option(plan, opts):
                v.append(Violation(rid, "installment_no_option_match", str(row.payment_plan)))
            maxi = profile.max_installment_months
            if pd.isna(maxi):
                v.append(Violation(rid, "installments_not_accepted", "max_installment_months blank"))
            elif len(plan) > float(maxi):
                v.append(Violation(rid, "installments_exceed_max", f"{len(plan)} > {maxi}"))
            if "installments" not in profile.payment_methods_user_will_consider:
                v.append(Violation(rid, "installments_not_in_methods", "user rejects installments"))

        if method == "wait":
            if "full_payment" not in profile.payment_methods_user_will_consider:
                v.append(Violation(rid, "wait_requires_full_payment", "user rejects full_payment"))

        # spending changes
        changes = parse_changes(row.spending_changes_needed)
        if len(changes) > 3:
            v.append(Violation(rid, "too_many_changes", f"{len(changes)}"))
        seen: set[str] = set()
        for action, event_id, new_amount in changes:
            if action not in ("stop", "reduce_to"):
                v.append(Violation(rid, "change_action", action))
                continue
            if event_id in seen:
                v.append(Violation(rid, "change_event_repeated", event_id))
            seen.add(event_id)
            if event_id not in events.index:
                v.append(Violation(rid, "change_unknown_event", event_id))
                continue
            ev = events.loc[event_id]
            if ev.user_id != r.user_id:
                v.append(Violation(rid, "change_foreign_event", event_id))
            if ev.flexibility not in FLEXIBLE:
                v.append(Violation(rid, "change_not_flexible", f"{event_id}={ev.flexibility}"))
            if ev.category in profile.expense_categories_to_protect:
                v.append(Violation(rid, "change_protected_category", f"{event_id}={ev.category}"))
            if action == "stop" and ev.category not in profile.expense_categories_user_is_willing_to_stop:
                v.append(Violation(rid, "stop_category_not_permitted", f"{event_id}={ev.category}"))
            if action == "reduce_to":
                if ev.category not in profile.expense_categories_user_is_willing_to_reduce:
                    v.append(Violation(rid, "reduce_category_not_permitted", f"{event_id}={ev.category}"))
                if pd.isna(ev.minimum_allowed_amount):
                    v.append(Violation(rid, "reduce_no_minimum", event_id))
                elif abs(new_amount - float(ev.minimum_allowed_amount)) > TOL:
                    v.append(
                        Violation(rid, "reduce_amount", f"{new_amount} != {ev.minimum_allowed_amount}")
                    )

        if not str(row.decision_explanation).strip():
            v.append(Violation(rid, "empty_explanation", ""))

    return v


def _matches_any_option(plan: list[tuple[pd.Timestamp, float]], opts: pd.DataFrame) -> bool:
    """An installment plan must reproduce a supplied option exactly."""
    if not plan:
        return False
    for o in opts.itertuples():
        if int(o.number_of_payments) != len(plan):
            continue
        if abs(float(o.payment_amount) - plan[0][1]) > TOL:
            continue
        freq = 0 if pd.isna(o.payment_frequency_days) else int(o.payment_frequency_days)
        expected = [o.first_payment_date + pd.Timedelta(days=freq * i) for i in range(len(plan))]
        if all(e == p[0] for e, p in zip(expected, plan)):
            return True
    return False


def assert_clean(output: pd.DataFrame, data: Dataset) -> None:
    violations = verify(output, data)
    if violations:
        lines = "\n".join(str(x) for x in violations[:40])
        more = f"\n... and {len(violations) - 40} more" if len(violations) > 40 else ""
        raise SystemExit(f"INVARIANT GATE FAILED ({len(violations)} violations):\n{lines}{more}")
