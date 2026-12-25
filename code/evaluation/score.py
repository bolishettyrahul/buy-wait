"""Per-field scorecard against the 25 labelled samples.

Mirrors the grader's per-field structure. Macro-F1 matters more than accuracy
here: the status distribution is roughly 36/28/24/12%, so plain accuracy hides
failure on the smallest class.

Every miss is also labelled with the direction it went wrong (OVER/UNDER,
TOO OPTIMISTIC/TOO CAUTIOUS, TOO EARLY/TOO LATE, MISSING/EXTRA), because a
skew in one direction points at a structural cause, not noise.
"""
from __future__ import annotations

import pathlib
import sys
from collections import Counter, defaultdict
from datetime import date

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import io_layer  # noqa: E402
import main as M  # noqa: E402

STATUS_RANK = {"not_affordable": 0, "affordable_later": 1, "affordable_with_plan": 2, "affordable_now": 3}
METHODS = {"full_payment", "partial_payment", "installments", "wait", "not_recommended"}


def macro_f1(truth: pd.Series, pred: pd.Series) -> tuple[float, pd.DataFrame]:
    labels = sorted(set(truth) | set(pred))
    rows = []
    for label in labels:
        tp = int(((pred == label) & (truth == label)).sum())
        fp = int(((pred == label) & (truth != label)).sum())
        fn = int(((pred != label) & (truth == label)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(dict(label=label, n=int((truth == label).sum()),
                         precision=round(precision, 3), recall=round(recall, 3), f1=round(f1, 3)))
    table = pd.DataFrame(rows)
    return float(table.f1.mean()), table


# ------------------------------------------------------------- field checks

def to_num(s):
    """None for blank or non-numeric — a missing value must not read as 0."""
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def close(pred, truth) -> bool:
    p, t = to_num(pred), to_num(truth)
    if p is None or t is None:
        return False
    return abs(p - t) <= max(1.0, 0.01 * abs(t))


def parse_plan(s) -> list[tuple]:
    if s in ("", "none", None):
        return []
    return [tuple(part.split(":")) for part in s.split("|")]


def same_plan(pred, truth) -> bool:
    p, t = parse_plan(pred), parse_plan(truth)
    if len(p) != len(t):
        return False
    return all(len(pp) == 2 and pp[0] == tt[0] and close(pp[1], tt[1]) for pp, tt in zip(p, t))


def parse_changes(s) -> set[tuple]:
    """Order-free, and reduce_to amounts compared at 2dp so 23.5 == 23.50."""
    out = set()
    for part in (s or "").split("|"):
        bits = part.strip().split(":")
        if bits[0] == "reduce_to" and len(bits) == 3:
            amount = to_num(bits[2])
            if amount is not None:
                bits[2] = round(amount, 2)
        out.add(tuple(bits))
    return out


def amount_note(pred, truth):
    p, t = to_num(pred), to_num(truth)
    if p is None:
        return "NOT A NUMBER", ""
    if t is None:
        return "NO TRUTH", ""
    pct = f" ({abs(p - t) / t:.1%})" if t else ""
    return ("OVER" if p > t else "UNDER"), f"by {abs(p - t):,.2f}{pct}"


def status_note(pred, truth):
    if pred not in STATUS_RANK or truth not in STATUS_RANK:
        return "INVALID VALUE", ""
    label = "TOO OPTIMISTIC" if STATUS_RANK[pred] > STATUS_RANK[truth] else "TOO CAUTIOUS"
    return label, f"{truth} -> {pred}"


def method_note(pred, truth):
    if pred not in METHODS:
        return "INVALID VALUE", ""
    return f"{truth} -> {pred}", ""


def date_note(pred, truth):
    if not pred:
        return "MISSING DATE", ""
    if not truth:
        return "SHOULD BE EMPTY", ""
    try:
        days = (date.fromisoformat(pred) - date.fromisoformat(truth)).days
    except ValueError:
        return "INVALID DATE", ""
    return ("TOO LATE" if days > 0 else "TOO EARLY"), f"by {abs(days)} days"


def plan_note(pred, truth):
    p, t = parse_plan(pred), parse_plan(truth)
    if len(p) != len(t):
        return "WRONG COUNT", f"{len(p)} payments, want {len(t)}"
    for i, (pp, tt) in enumerate(zip(p, t), 1):
        if len(pp) != 2:
            return "MALFORMED", f"payment {i}"
        if pp[0] != tt[0]:
            return "WRONG DATE", f"payment {i}: {pp[0]} want {tt[0]}"
        if not close(pp[1], tt[1]):
            label, detail = amount_note(pp[1], tt[1])
            return f"AMOUNT {label}", f"payment {i} {detail}"
    return "OK", ""


def changes_note(pred, truth):
    p, t = parse_changes(pred), parse_changes(truth)
    show = lambda items: ", ".join(":".join(map(str, x)) for x in sorted(items, key=str))  # noqa: E731
    missing, extra = t - p, p - t
    label = "MISSING + EXTRA" if missing and extra else "MISSING" if missing else "EXTRA"
    return label, f"missing [{show(missing)}] extra [{show(extra)}]"


CHECKS = {
    "amount_safe_to_pay": (close, amount_note),
    "affordability_status": (str.__eq__, status_note),
    "recommended_payment_method": (str.__eq__, method_note),
    "payment_plan": (same_plan, plan_note),
    "earliest_date_for_full_payment": (str.__eq__, date_note),
    "spending_changes_needed": (lambda p, t: parse_changes(p) == parse_changes(t), changes_note),
}


def as_text(frame: pd.DataFrame) -> pd.DataFrame:
    """Blank cells come back from pandas as NaN; compare them as ''."""
    return frame.fillna("").astype(str)


def main() -> None:
    data = io_layer.load()
    truth = data.samples.set_index("request_id")
    pred = M.run(use_samples=True)[0].set_index("request_id").reindex(truth.index)
    n = len(truth)
    t_txt, p_txt = as_text(truth[list(CHECKS)]), as_text(pred[list(CHECKS)])

    print("=" * 72)
    print(f"PER-FIELD SCORECARD  (n={n} labelled samples)")
    print("=" * 72)

    # --- per-request misses, each labelled with how it went wrong
    print("\n--- misses by request ---")
    score = {col: 0 for col in CHECKS}
    tally: dict[str, Counter] = defaultdict(Counter)
    for rid in truth.index:
        if pred.loc[rid].isna().all():
            print(f"{rid}: MISSING PREDICTION")
            continue
        wrong = []
        for col, (check, note) in CHECKS.items():
            got, want = p_txt.at[rid, col], t_txt.at[rid, col]
            if check(got, want):
                score[col] += 1
                continue
            label, detail = note(got, want)
            tally[col][label] += 1
            wrong.append(f"{col}: got {got!r} want {want!r}  {label} {detail}".rstrip())
        if wrong:
            print(rid + "\n   " + "\n   ".join(wrong))

    print("\n--- accuracy per column (amounts within max(1, 1%)) ---")
    for col, hits in score.items():
        print(f"{col:32} {hits}/{n}")

    print("\n--- how the misses went wrong ---")
    for col, counts in tally.items():
        print(f"{col:32} " + ", ".join(f"{label}: {c}" for label, c in counts.most_common()))

    # --- macro-F1: what the grader scores on the two classification fields
    for field in ("affordability_status", "recommended_payment_method"):
        t, p = t_txt[field], p_txt[field]
        f1, table = macro_f1(t, p)
        print(f"\n--- {field} ---")
        print(f"accuracy = {(t == p).mean():.3f}   macro-F1 = {f1:.3f}")
        print(table.to_string(index=False))

    # --- amount_safe_to_pay: against truth, and against requested for comparison
    ts = truth.amount_safe_to_pay.astype(float)
    ps = pred.amount_safe_to_pay.astype(float)
    rel_req = (ps - ts).abs() / truth.requested_amount.astype(float)
    nonzero = ts != 0
    rel_truth = ((ps - ts).abs() / ts)[nonzero]
    print("\n--- amount_safe_to_pay ---")
    print(f"vs truth     : median miss = {rel_truth.median():.1%}   worst = {rel_truth.max():.1%}   "
          f"within 5% = {(rel_truth <= 0.05).sum()}/{int(nonzero.sum())}")
    print(f"vs requested : MAE = {rel_req.mean():.4f}   within 1% = {(rel_req < 0.01).sum()}/{n}   "
          f"within 5% = {(rel_req < 0.05).sum()}/{n}")

    # --- earliest_date_for_full_payment
    te, pe = t_txt.earliest_date_for_full_payment, p_txt.earliest_date_for_full_payment
    both = [(a, b) for a, b in zip(te, pe) if a and b]
    print("\n--- earliest_date_for_full_payment ---")
    if both:
        days = [abs((pd.Timestamp(a) - pd.Timestamp(b)).days) for a, b in both]
        print(f"when both present: n={len(days)}  MAE = {sum(days)/len(days):.1f} days")
    print(f"empty agreement = {((te == '') == (pe == '')).sum()}/{n}")

    # --- decision_explanation
    tx = truth.decision_explanation.astype(str)
    px = pred.decision_explanation.fillna("").astype(str)
    print("\n--- explanation (first 3 mismatches) ---")
    print(f"exact match = {(tx == px).sum()}/{n}")
    for rid in [r for r in truth.index if tx[r] != px[r]][:3]:
        print(f"  {rid}\n    truth: {tx[rid]}\n    pred : {px[rid]}")


if __name__ == "__main__":
    main()
