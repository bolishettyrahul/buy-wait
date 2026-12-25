"""Example label-free invariants for scripts/check_invariants.py. Copy and rewrite.

Write one rule per sentence of the spec that constrains an output row: allowed
values, bounds, formats, and every definition that links two fields (A means B).
Each rule returns an error string, or None when the row is fine.
Compare values only in the same units (currency, timezone, period): an invariant that
compares a converted output with an unconverted input passes silently on exactly the
rows it should catch.
`row` is the output row, `inp` the matching input row (or None), `ctx` whatever
load_context() returned.
"""
import re

ALLOWED = {"decision": {"approve", "approve_with_conditions", "defer", "reject"}}
# Legal (decision, method) pairs, from the spec's definitions.
LEGAL_PAIRS = {("approve", "pay_now"), ("approve_with_conditions", "plan"), ("defer", "wait"), ("reject", "none")}


def load_context(dataset_dir):
    return None  # e.g. read an options table to check plans against supplied offers


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def rule_allowed_values(row, inp, ctx):
    bad = [f"{c}={row[c]!r}" for c, ok in ALLOWED.items() if row.get(c) not in ok]
    return ", ".join(bad) or None


def rule_legal_pair(row, inp, ctx):
    pair = (row.get("decision"), row.get("method"))
    return None if pair in LEGAL_PAIRS else f"illegal pair {pair}"


def rule_amount_bounds(row, inp, ctx):
    amt, cap = num(row.get("amount")), num((inp or {}).get("requested_amount"))
    if amt is None:
        return "amount is not a number"
    return None if cap is None or 0 <= amt <= cap + 0.01 else f"{amt} outside [0, {cap}]"


def rule_definition_links(row, inp, ctx):
    # Spec: "approve = the full amount is safe today" and "amount = the most that is safe today".
    # So approve <=> amount == requested. Two fields computed separately drift apart here first.
    amt, cap = num(row.get("amount")), num((inp or {}).get("requested_amount"))
    if amt is None or cap is None:
        return None
    if (row.get("decision") == "approve") != (abs(amt - cap) <= 0.01):
        return f"decision={row.get('decision')} but amount {amt} vs requested {cap}"
    return None


def rule_empty_when_rejected(row, inp, ctx):
    if row.get("decision") == "reject" and row.get("due_date"):
        return "reject must leave due_date empty"
    return None


def rule_date_format(row, inp, ctx):
    d = row.get("due_date", "")
    return None if not d or re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) else f"bad date {d!r}"
