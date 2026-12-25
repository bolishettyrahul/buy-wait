"""Oracle test (dup.md 14): is the decision engine really innocent?

I claimed "every miss traces to the forecaster". That claim must be tested, not
asserted. The test feeds a CORRECTED forecast into the unmodified decision
engine and compares against the ground-truth labels.

    ground-truth forecast -> my decision engine -> compare to ground-truth labels

    25/25  => the decision engine is correct and forecasting is the bottleneck
    < 25   => there is ALSO a decision-policy problem

How the oracle is built
-----------------------
The dataset publishes amount_safe_to_pay, which recovers the trough VALUE
(safe + minimum_balance). It does not publish the curve. So the oracle shifts my
whole projected curve by a constant:

    offset = true_trough - my_trough

This makes the trough level exactly right while preserving the curve's shape and
timing. It is therefore a test of the LEVEL of the forecast only. Residual
misses after the shift are caused either by curve SHAPE/timing or by decision
policy, and the report separates those two.
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import changes as C  # noqa: E402
import decide as D  # noqa: E402
import forecast as F  # noqa: E402
import fx as FX  # noqa: E402
import io_layer  # noqa: E402
import render as R  # noqa: E402
import state as S  # noqa: E402
import verify as V  # noqa: E402
from extract import cache as EC  # noqa: E402


def main() -> None:
    data = io_layer.load()
    rates = FX.FxTable(data.rates)
    evidence = EC.evidence_for(data.messages)
    images = EC.load_image_amounts()
    truth = data.samples.set_index("request_id")

    rows = []
    for r in data.samples.itertuples():
        prof = data.profile(r.user_id)
        st = S.build_state(data, rates, r.user_id, r.request_date,
                           evidence=evidence.get(r.user_id), image_amounts=images)

        # --- decision on MY forecast ---
        own = D.decide(st, r, prof, data.request_options(r.request_id))

        # --- decision on the LEVEL-CORRECTED forecast ---
        my_trough = F.build_curve(st).trough()
        true_safe = float(r.amount_safe_to_pay)
        requested = float(r.requested_amount)
        minimum = float(prof.minimum_balance_to_keep)
        capped = true_safe >= requested - 1e-6
        # amount_safe_to_pay is CAPPED at requested_amount, so a capped row tells us
        # only that trough >= requested + minimum - a LOWER bound. Shifting DOWN to
        # that bound would manufacture a failure, so a capped row is raised to the
        # bound only if it currently sits below it. An uncapped row is exact.
        if capped:
            st.opening_balance += max(0.0, (requested + minimum) - my_trough)
        else:
            st.opening_balance += (true_safe + minimum) - my_trough
        oracle = D.decide(st, r, prof, data.request_options(r.request_id))

        # --- POLICY oracle: inject every forecast-derived quantity -------------
        # safe, earliest AND plan safety. The plan the ground truth chose is by
        # definition safe, so asserting that removes the last curve dependency and
        # leaves only the ranking and label mapping under test.
        true_earliest = (None if pd.isna(r.earliest_date_for_full_payment)
                         else pd.Timestamp(r.earliest_date_for_full_payment))
        true_plan = V.parse_plan(r.payment_plan)
        # A plan that the ground truth reached only AFTER spending changes is NOT
        # safe on its own, so asserting it would erase the affordable_now vs
        # affordable_with_plan distinction. Only changeless plans are asserted.
        truth_needed_changes = bool(V.parse_changes(r.spending_changes_needed))

        def known_safe(payments, _truth=true_plan, _changes=truth_needed_changes):
            if not _truth or _changes:
                return None  # fall back to the real curve-based check
            if len(payments) != len(_truth):
                return None
            same = all(a[0] == b[0] and abs(a[1] - b[1]) < 0.01
                       for a, b in zip(payments, _truth))
            return True if same else None

        policy = D.decide(st, r, prof, data.request_options(r.request_id),
                          override_safe=true_safe, override_earliest=true_earliest,
                          plan_safe_override=known_safe)

        rows.append(dict(
            request_id=r.request_id,
            true_status=r.affordability_status, true_method=r.recommended_payment_method,
            own_status=own.affordability_status, own_method=own.recommended_payment_method,
            orc_status=oracle.affordability_status, orc_method=oracle.recommended_payment_method,
            pol_status=policy.affordability_status, pol_method=policy.recommended_payment_method,
            capped=capped,
            true_ratio=round(true_safe / requested, 3),
            own_ratio=round(own.amount_safe_to_pay / requested, 3),
            orc_ratio=round(oracle.amount_safe_to_pay / requested, 3),
            true_changes=str(r.spending_changes_needed),
            orc_changes=C.format_changes(oracle.changes),
        ))

    df = pd.DataFrame(rows)
    df["own_ok"] = (df.true_status == df.own_status) & (df.true_method == df.own_method)
    df["orc_ok"] = (df.true_status == df.orc_status) & (df.true_method == df.orc_method)
    df["pol_ok"] = (df.true_status == df.pol_status) & (df.true_method == df.pol_method)
    pd.set_option("display.width", 250)

    print("=" * 118)
    print("ORACLE TEST - ground-truth forecast LEVEL into the unmodified decision engine")
    print("=" * 118)
    show = ["request_id", "true_ratio", "own_ratio", "orc_ratio",
            "true_status", "own_status", "orc_status",
            "true_method", "own_method", "orc_method", "own_ok", "orc_ok"]
    print(df[show].to_string(index=False))

    print(f"\n  my forecast                  : {int(df.own_ok.sum())}/25 rows correct")
    print(f"  + corrected trough LEVEL     : {int(df.orc_ok.sum())}/25 rows correct")
    print(f"  + injected safe+earliest+plans: {int(df.pol_ok.sum())}/25 rows correct   <- POLICY TEST")

    fixed = df[(~df.own_ok) & df.orc_ok]
    still = df[~df.orc_ok]
    broke = df[df.own_ok & (~df.orc_ok)]
    pol_still = df[~df.pol_ok]

    print(f"\n  FIXED by a correct forecast level : {len(fixed)}  "
          f"-> {', '.join(fixed.request_id) or 'none'}")
    print(f"  STILL wrong with a correct level  : {len(still)}  "
          f"-> {', '.join(still.request_id) or 'none'}")
    if len(broke):
        print(f"  BROKEN by the oracle              : {len(broke)}  "
              f"-> {', '.join(broke.request_id)}")

    print(f"\n  Still wrong under the POLICY oracle: {len(pol_still)}  "
          f"-> {', '.join(pol_still.request_id) or 'none'}")
    print("  Those, and only those, are decision-POLICY faults.")
    print("  Everything else is a forecast fault (level, or curve shape/timing).")

    print("\n" + "=" * 118)
    if df.pol_ok.sum() == len(df):
        print("VERDICT: the DECISION ENGINE is correct - it reproduces every label once given")
        print("the published forecast quantities. Forecasting is the bottleneck (dup.md 15),")
        print("so the next step is forecast ablation, not decision-policy work.")
    else:
        print("VERDICT: a DECISION-POLICY fault remains on the rows listed above.")
    if len(still):
        print("\nRows still wrong with only the LEVEL corrected (shape/timing evidence):")
        for row in still.itertuples():
            print(f"\n  {row.request_id}: truth {row.true_status}/{row.true_method}"
                  f"   oracle {row.orc_status}/{row.orc_method}")
            print(f"      ratio true={row.true_ratio} oracle={row.orc_ratio}")
            print(f"      changes truth={row.true_changes}  oracle={row.orc_changes}")


if __name__ == "__main__":
    main()
