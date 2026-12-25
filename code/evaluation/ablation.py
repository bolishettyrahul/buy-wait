"""Forecast ablation (dup.md Test C).

Removes one cash-flow component at a time and records the trough. Whichever
removal moves a row toward its target names the component responsible for that
row's error. This is more actionable than another parameter sweep because it
points at a component rather than a number.
"""
from __future__ import annotations

import copy
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import forecast as F  # noqa: E402
import fx as FX  # noqa: E402
import io_layer  # noqa: E402
import state as S  # noqa: E402
from extract import cache as EC  # noqa: E402


def without(st, *, variable=False, recurring_exp=False, income=False, explicit=False):
    s = copy.deepcopy(st)
    if variable:
        s.variable_daily = {}
    if recurring_exp:
        s.recurring = [x for x in s.recurring if x.direction != "debit"]
    if income:
        s.recurring = [x for x in s.recurring if x.direction != "credit"]
        s.explicit = [(w, v, e) for (w, v, e) in s.explicit if v < 0]
    if explicit:
        s.explicit = []
    return s


def main() -> None:
    data = io_layer.load()
    rates = FX.FxTable(data.rates)
    evidence = EC.evidence_for(data.messages)
    images = EC.load_image_amounts()

    rows = []
    for r in data.samples.itertuples():
        if float(r.amount_safe_to_pay) >= float(r.requested_amount) - 1e-6:
            continue
        prof = data.profile(r.user_id)
        target = float(r.amount_safe_to_pay) + float(prof.minimum_balance_to_keep)
        full = S.build_state(data, rates, r.user_id, r.request_date,
                             evidence=evidence.get(r.user_id), image_amounts=images)
        no_ev = S.build_state(data, rates, r.user_id, r.request_date,
                              evidence=None, image_amounts=images)
        no_img = S.build_state(data, rates, r.user_id, r.request_date,
                               evidence=evidence.get(r.user_id), image_amounts=None)
        base = F.build_curve(full).trough()
        variants = {
            "full": base,
            "-variable": F.build_curve(without(full, variable=True)).trough(),
            "-recur_exp": F.build_curve(without(full, recurring_exp=True)).trough(),
            "-income": F.build_curve(without(full, income=True)).trough(),
            "-explicit": F.build_curve(without(full, explicit=True)).trough(),
            "-evidence": F.build_curve(no_ev).trough(),
            "-images": F.build_curve(no_img).trough(),
        }
        row = dict(rid=r.request_id, target=round(target, 2), full=round(base, 2),
                   err=round(base - target, 2))
        for k, v in variants.items():
            if k == "full":
                continue
            row[k] = round(v - base, 2)          # how much this component moves the trough
        row["closest"] = min(variants, key=lambda k: abs(variants[k] - target))
        rows.append(row)

    df = pd.DataFrame(rows)
    df["ape"] = (df.err.abs() / df.target.abs().clip(lower=1)).round(4)
    pd.set_option("display.width", 240)
    print("Each component column = how far the trough MOVES when that component is removed.")
    print("'closest' = which variant lands nearest the target (full = no single component to blame).\n")
    print(df.sort_values("ape", ascending=False).to_string(index=False))
    print("\nWhich variant is closest to target, counted across rows:")
    print(df.closest.value_counts().to_string())


if __name__ == "__main__":
    main()
