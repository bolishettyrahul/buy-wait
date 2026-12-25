"""Decision-boundary analysis (dup.md Test 5).

A label flips when the projected trough crosses minimum_balance. A row whose
trough sits just above or just below that line is decided by forecast noise, not
by the user's finances:

    minimum  = 10,000
    trough   =  9,800   -> not_affordable
    trough   = 10,200   -> affordable_now

This measures how much of the dataset lives in that danger zone, and therefore
how much of the score is exposed to small forecast errors. It is a risk
measurement, not a tuning knob: the fix for a near-boundary row is a better
forecast, never a softened minimum balance (dup.md 12).
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import decide as D  # noqa: E402
import forecast as F  # noqa: E402
import fx as FX  # noqa: E402
import io_layer  # noqa: E402
import state as S  # noqa: E402
from extract import cache as EC  # noqa: E402

# A row is "near the boundary" when a perturbation of this size flips the test.
BANDS = (0.01, 0.02, 0.05, 0.10)


def margin_rows(data, rates, evidence, images, requests):
    """For each request: how far is the decisive quantity from its threshold?"""
    out = []
    for r in requests.itertuples():
        prof = data.profile(r.user_id)
        st = S.build_state(data, rates, r.user_id, r.request_date,
                           evidence=evidence.get(r.user_id), image_amounts=images)
        curve = F.build_curve(st)
        requested = float(r.requested_amount)
        minimum = st.minimum_balance
        trough = curve.trough()
        safe = F.safe_amount_today(st, curve, requested)

        # Boundary 1: does the trough clear the minimum at all?
        headroom = trough - minimum
        # Boundary 2: does paying in full today stay safe? This is the test that
        # separates affordable_now from everything else.
        full_today = F.build_curve(st, extra_payments=[(r.request_date, requested)]).trough()
        full_margin = full_today - minimum

        out.append(dict(
            request_id=r.request_id,
            requested=requested, minimum=minimum, trough=round(trough, 2),
            safe=round(safe, 2),
            headroom=round(headroom, 2),
            full_margin=round(full_margin, 2),
            # normalise by the requested amount: that is the scale a forecast
            # error has to beat to flip this row
            rel_full_margin=abs(full_margin) / max(1.0, requested),
            decision=D.decide(st, r, prof, data.request_options(r.request_id)).affordability_status,
        ))
    return pd.DataFrame(out)


def main() -> None:
    data = io_layer.load()
    rates = FX.FxTable(data.rates)
    evidence = EC.evidence_for(data.messages)
    images = EC.load_image_amounts()

    pd.set_option("display.width", 220)

    for name, requests in (("EVAL (250 requests)", data.requests),
                           ("LABELLED SAMPLES (25)", data.samples)):
        df = margin_rows(data, rates, evidence, images, requests)
        print("=" * 100)
        print(f"DECISION-BOUNDARY EXPOSURE - {name}")
        print("=" * 100)
        print("  How close is 'pay in full today' to the minimum-balance line?")
        print("  rel_margin = |trough after full payment - minimum| / requested_amount\n")
        for band in BANDS:
            n = int((df.rel_full_margin < band).sum())
            print(f"    within {band * 100:>5.1f}% of the line : {n:>3d} rows "
                  f"({100 * n / len(df):>5.1f}%)  <- a {band * 100:.0f}% forecast error flips these")
        print(f"\n    median rel margin : {df.rel_full_margin.median():.3f}")
        print(f"    rows with margin > 50% (decided comfortably): "
              f"{int((df.rel_full_margin > 0.5).sum())}/{len(df)}")
        print()

    # Which labelled rows are actually near the line, and did we get them right?
    df = margin_rows(data, rates, evidence, images, data.samples)
    truth = data.samples.set_index("request_id")
    df["true_status"] = df.request_id.map(truth.affordability_status)
    df["correct"] = df.decision == df.true_status
    near = df.nsmallest(8, "rel_full_margin")
    print("=" * 100)
    print("THE 8 LABELLED ROWS CLOSEST TO THE DECISION BOUNDARY")
    print("=" * 100)
    print(near[["request_id", "requested", "minimum", "trough", "full_margin",
                "rel_full_margin", "true_status", "decision", "correct"]].to_string(index=False))
    print(f"\n  accuracy on the 8 closest rows : {int(near.correct.sum())}/8")
    far = df.nlargest(len(df) - 8, "rel_full_margin")
    print(f"  accuracy on the 17 rest         : {int(far.correct.sum())}/{len(far)}")
    print("\n  If accuracy is clearly worse near the line, the residual error is")
    print("  boundary noise rather than a systematic modelling fault.")


if __name__ == "__main__":
    main()
