"""Controlled parameter sweep (dup.md step 27).

Run only AFTER the structural tests, and read with overfitting in mind: 21 rows
is a small calibration set, so a configuration that wins on the median but moves
only one or two rows is noise, not a finding.

Every knob here is a structural modelling choice with a defensible meaning, not
a free multiplier. There is deliberately no "expense scale factor": inventing one
would lower the score without any financial justification.
"""
from __future__ import annotations

import itertools
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import forecast as F  # noqa: E402
import main as M  # noqa: E402
from score import macro_f1  # noqa: E402
import fx as FX  # noqa: E402
import io_layer  # noqa: E402
import state as S  # noqa: E402
from extract import cache as EC  # noqa: E402


def end_to_end(data) -> tuple[float, float]:
    """The real objective: the two scored categorical fields."""
    truth = data.samples.set_index("request_id")
    pred = M.run(use_samples=True)[0].set_index("request_id").loc[truth.index]
    return (macro_f1(truth.affordability_status.astype(str),
                     pred.affordability_status.astype(str))[0],
            macro_f1(truth.recommended_payment_method.astype(str),
                     pred.recommended_payment_method.astype(str))[0])


def evaluate(data, rates, evidence, images) -> tuple[pd.Series, list[float]]:
    errors, apes = [], []
    for r in data.samples.itertuples():
        if float(r.amount_safe_to_pay) >= float(r.requested_amount) - 1e-6:
            continue
        prof = data.profile(r.user_id)
        st = S.build_state(data, rates, r.user_id, r.request_date,
                           evidence=evidence.get(r.user_id), image_amounts=images)
        curve = F.build_curve(st)
        target = float(r.amount_safe_to_pay) + float(prof.minimum_balance_to_keep)
        err = curve.trough() - target
        errors.append(err)
        apes.append(abs(err) / max(1.0, abs(target)))
    return pd.Series(apes), errors


def main() -> None:
    data = io_layer.load()
    rates = FX.FxTable(data.rates)
    evidence = EC.evidence_for(data.messages)
    images = EC.load_image_amounts()

    base_ape, _ = evaluate(data, rates, evidence, images)
    baseline = dict(
        lookback=S.LOOKBACK_DAYS, min_occ=S.MIN_OCCURRENCES,
        var_period=S.VARIABLE_PERIOD,
    )

    grid = dict(
        lookback=[120, 150, 185],
        min_occ=[2, 3],
        var_period=["span", "span_plus_gap"],
    )

    rows = []
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        cfg = dict(zip(keys, combo))
        S.LOOKBACK_DAYS = cfg["lookback"]
        S.MIN_OCCURRENCES = cfg["min_occ"]
        S.VARIABLE_PERIOD = cfg["var_period"]
        ape, _ = evaluate(data, rates, evidence, images)
        f1_status, f1_method = end_to_end(data)
        improved = int((ape.to_numpy() < base_ape.to_numpy() - 1e-9).sum())
        worsened = int((ape.to_numpy() > base_ape.to_numpy() + 1e-9).sum())
        rows.append(dict(**cfg,
                         median=round(float(ape.median()), 4),
                         mean=round(float(ape.mean()), 4),
                         w1=int((ape < 0.01).sum()),
                         f1_status=round(f1_status, 3), f1_method=round(f1_method, 3),
                         f1_sum=round(f1_status + f1_method, 3),
                         better=improved, worse=worsened))

    # restore
    S.LOOKBACK_DAYS = baseline["lookback"]
    S.MIN_OCCURRENCES = baseline["min_occ"]
    S.VARIABLE_PERIOD = baseline["var_period"]

    df = pd.DataFrame(rows).sort_values("f1_sum", ascending=False)
    pd.set_option("display.width", 220)
    print("baseline: ", baseline)
    print(f"baseline median={base_ape.median():.4f} mean={base_ape.mean():.4f} "
          f"within1%={(base_ape < 0.01).sum()}/{len(base_ape)}\n")
    print(df.to_string(index=False))
    best = df.iloc[0]
    print(f"\nbest by median: {dict(best[keys])}")
    print(f"  median {best['median']}  mean {best['mean']}  within1% {best['w1']}  "
          f"better {best['better']} rows / worse {best['worse']} rows")
    print("\nRead with care: a config that improves the median while worsening as many rows")
    print("as it improves is fitting noise on 21 samples, not modelling the data better.")


if __name__ == "__main__":
    main()
