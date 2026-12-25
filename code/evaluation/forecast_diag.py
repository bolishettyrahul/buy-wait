"""Forecaster diagnostics (dup.md steps 2-6, 24, 25).

Answers "why is this row wrong", not merely "this row is wrong".

Term definitions used throughout:
  target trough      - the lowest balance the ground truth implies, recovered as
                       amount_safe_to_pay + minimum_balance_to_keep
  predicted trough   - the lowest point of our projected daily balance
  signed error       - predicted - target. Positive means we are OPTIMISTIC.
  APE                - absolute percentage error against the target
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import forecast as F  # noqa: E402
import fx as FX  # noqa: E402
import io_layer  # noqa: E402
import state as S  # noqa: E402
from extract import cache as EC  # noqa: E402

pd.set_option("display.width", 250)

NL = chr(10)


def build_targets():
    """The 21 rows whose trough is recoverable (uncapped samples)."""
    data = io_layer.load()
    rates = FX.FxTable(data.rates)
    evidence = EC.evidence_for(data.messages)
    images = EC.load_image_amounts()
    rows = []
    for r in data.samples.itertuples():
        if float(r.amount_safe_to_pay) >= float(r.requested_amount) - 1e-6:
            continue  # capped: the trough is hidden by the cap
        prof = data.profile(r.user_id)
        st = S.build_state(data, rates, r.user_id, r.request_date,
                           evidence=evidence.get(r.user_id), image_amounts=images)
        rows.append((r, prof, st))
    return data, rows


def independent_balance(st: S.FinancialState) -> pd.Series:
    """Reconstruct the daily balance WITHOUT calling build_curve.

    Deliberately written with different mechanics (explicit day loop, running
    total) so a shared bug cannot hide. If this agrees with build_curve, the
    projection arithmetic is self-consistent - it does NOT prove the projection
    is correct.
    """
    days = pd.date_range(st.request_date, st.horizon_end, freq="D")
    inflow = {d: 0.0 for d in days}

    for when, signed, _ in st.explicit:
        if st.request_date <= when <= st.horizon_end:
            inflow[when] = inflow.get(when, 0.0) + signed

    skip = st.suppressed_occurrences
    for series in st.recurring:
        step = pd.Timedelta(days=series.freq_days)
        when = series.last_seen + step
        while when <= st.horizon_end:
            if when >= st.request_date and (series.event_id, when.normalize()) not in skip:
                signed = -series.amount if series.direction == "debit" else series.amount
                inflow[when] = inflow.get(when, 0.0) + signed
            when = when + step

    per_day = sum(st.variable_daily.values())
    balance, running = [], st.opening_balance
    for i, d in enumerate(days):
        running += inflow.get(d, 0.0)
        if per_day and (i >= 1 or not F.VARIABLE_STARTS_NEXT_DAY):
            running -= per_day
        balance.append(running)
    return pd.Series(balance, index=days)


def decompose(st: S.FinancialState, upto: pd.Timestamp) -> dict:
    """Cash-flow components accumulated from request_date up to `upto`."""
    out = {"opening": st.opening_balance, "explicit_in": 0.0, "explicit_out": 0.0,
           "recur_in": 0.0, "recur_out": 0.0, "variable_out": 0.0}
    for when, signed, _ in st.explicit:
        if st.request_date <= when <= upto:
            key = "explicit_in" if signed > 0 else "explicit_out"
            out[key] += signed
    skip = st.suppressed_occurrences
    for series in st.recurring:
        for when in series.occurrences(st.request_date, upto):
            if (series.event_id, when.normalize()) in skip:
                continue
            signed = -series.amount if series.direction == "debit" else series.amount
            out["recur_in" if signed > 0 else "recur_out"] += signed
    days = max(0, (upto - st.request_date).days)
    out["variable_out"] = -sum(st.variable_daily.values()) * days
    return out


def main() -> None:
    data, rows = build_targets()

    # ---------- STEP 2: reproduce every target, with signed error ----------
    table = []
    for r, prof, st in rows:
        curve = F.build_curve(st)
        target = float(r.amount_safe_to_pay) + float(prof.minimum_balance_to_keep)
        predicted = curve.trough()
        signed = predicted - target
        ape = abs(signed) / max(1.0, abs(target))
        table.append(dict(
            request_id=r.request_id, user=r.user_id,
            target=round(target, 2), predicted=round(predicted, 2),
            signed_error=round(signed, 2), ape=round(ape, 4),
            trough_date=curve.trough_date().date(),
            verdict="CLOSE" if ape < 0.01 else ("TOO_HIGH" if signed > 0 else "TOO_LOW"),
        ))
    df = pd.DataFrame(table).sort_values("ape", ascending=False)
    df["class"] = df.signed_error.apply(
        lambda e: "NEAR_ZERO" if abs(e) < 1e-9 else ("POSITIVE" if e > 0 else "NEGATIVE"))
    print("=" * 120)
    print("STEP 2 - ALL 21 TARGETS, sorted by APE descending")
    print("=" * 120)
    print(df.to_string(index=False))

    # ---------- TROUGH LOCATION (temporal accuracy) ----------
    # The ground truth gives amount_safe_to_pay, which recovers the trough VALUE.
    # It does NOT give the trough DATE - that quantity is unobservable, so a
    # "target trough date" column cannot be computed and is deliberately absent.
    # earliest_date_for_full_payment IS published, and it is a second, temporal
    # constraint on the same curve, so it is the usable proxy for trough timing.
    print(NL + "=" * 120)
    print("TROUGH LOCATION - temporal accuracy via the one published date")
    print("=" * 120)
    loc = []
    for r, prof, st in rows:
        curve = F.build_curve(st)
        requested = float(r.requested_amount)
        pred_earliest = F.earliest_full_payment_date(st, curve, requested)
        true_earliest = (None if pd.isna(r.earliest_date_for_full_payment)
                         else pd.Timestamp(r.earliest_date_for_full_payment))
        delta = (None if (pred_earliest is None or true_earliest is None)
                 else (pred_earliest - true_earliest).days)
        loc.append(dict(
            request_id=r.request_id,
            predicted_trough_date=curve.trough_date().date(),
            predicted_trough_day=int(curve.balance.argmin()),
            true_earliest=None if true_earliest is None else true_earliest.date(),
            pred_earliest=None if pred_earliest is None else pred_earliest.date(),
            date_delta_days=delta,
        ))
    ldf = pd.DataFrame(loc)
    print(ldf.to_string(index=False))
    both = ldf.date_delta_days.dropna()
    print(f"{NL}  earliest_date exact match : {(both == 0).sum()}/{len(both)} (both present)")
    print(f"  mean signed date delta    : {both.mean():+.1f} days "
          f"({'we are LATE' if both.mean() > 0 else 'we are EARLY'})")
    print(f"  mean |date delta|         : {both.abs().mean():.1f} days")
    print(f"  presence agreement        : "
          f"{(ldf.true_earliest.isna() == ldf.pred_earliest.isna()).sum()}/{len(ldf)}")
    print("  NOTE: the target trough DATE is not published anywhere in the dataset,")
    print("        so it cannot be measured directly. This is the closest observable.")
    print(f"{NL}  predicted trough day distribution: "
          f"min={ldf.predicted_trough_day.min()} median={int(ldf.predicted_trough_day.median())} "
          f"max={ldf.predicted_trough_day.max()}")

    # ---------- STEP 24: systematic bias? ----------
    print("\n" + "=" * 120)
    print("STEP 24 - ERROR SIGN ANALYSIS  (is the forecaster biased in one direction?)")
    print("=" * 120)
    hi = df[df.verdict == "TOO_HIGH"]
    lo = df[df.verdict == "TOO_LOW"]
    close = df[df.verdict == "CLOSE"]
    print(f"  by sign  POSITIVE {int((df['class'] == 'POSITIVE').sum()):2d}   "
          f"NEGATIVE {int((df['class'] == 'NEGATIVE').sum()):2d}   "
          f"NEAR_ZERO {int((df['class'] == 'NEAR_ZERO').sum()):2d}")
    print(f"  TOO_HIGH (optimistic) : {len(hi):2d} rows")
    print(f"  TOO_LOW  (pessimistic): {len(lo):2d} rows")
    print(f"  CLOSE    (within 1%)  : {len(close):2d} rows")
    print(f"  mean signed error   : {df.signed_error.mean():,.2f}")
    print(f"  median signed error : {df.signed_error.median():,.2f}")
    print(f"  median APE          : {df.ape.median():.4f}")
    print(f"  mean APE            : {df.ape.mean():.4f}")
    print(f"  P90 APE             : {df.ape.quantile(0.9):.4f}")
    print(f"  max APE             : {df.ape.max():.4f}")
    verdict = ("MIXED - no global correction is valid"
               if len(hi) and len(lo) else "ONE-SIDED - a structural cause is likely")
    print(f"  => {verdict}")

    # ---------- STEP 4: independent reconciliation ----------
    print("\n" + "=" * 120)
    print("STEP 4 - INDEPENDENT RECONCILIATION  (second implementation, different mechanics)")
    print("=" * 120)
    worst = 0.0
    for r, prof, st in rows:
        a = F.build_curve(st).balance
        b = independent_balance(st).to_numpy()
        worst = max(worst, float(abs(a - b).max()))
    print(f"  max |build_curve - independent| across all 21 rows: {worst:.6f}")
    print("  PASS" if worst < 0.01 else "  MISMATCH - investigate")
    print("  This proves the projection arithmetic is self-consistent.")
    print("  It does NOT prove the projected cash flows are the right ones.")

    # ---------- STEPS 5 & 6: income-only and expense-only ----------
    print("\n" + "=" * 120)
    print("STEPS 5 & 6 - COMPONENT MAGNITUDES AT OUR PREDICTED TROUGH DATE")
    print("=" * 120)
    parts = []
    for r, prof, st in rows:
        curve = F.build_curve(st)
        tdate = curve.trough_date()
        d = decompose(st, tdate)
        target = float(r.amount_safe_to_pay) + float(prof.minimum_balance_to_keep)
        parts.append(dict(
            request_id=r.request_id, days=(tdate - st.request_date).days,
            opening=round(d["opening"], 2),
            income=round(d["explicit_in"] + d["recur_in"], 2),
            recurring_exp=round(d["recur_out"], 2),
            explicit_exp=round(d["explicit_out"], 2),
            variable_exp=round(d["variable_out"], 2),
            predicted=round(curve.trough(), 2), target=round(target, 2),
            error=round(curve.trough() - target, 2),
        ))
    pdf = pd.DataFrame(parts)
    pdf["err_vs_income"] = (pdf.error.abs() / pdf.income.abs().clip(lower=1)).round(3)
    pdf["err_vs_variable"] = (pdf.error.abs() / pdf.variable_exp.abs().clip(lower=1)).round(3)
    print(pdf.to_string(index=False))

    # ---------- STEP 25: catastrophic rows ----------
    print("\n" + "=" * 120)
    print("STEP 25 - WORST 5 ROWS, cash flows around the trough")
    print("=" * 120)
    lookup = {r.request_id: (r, prof, st) for r, prof, st in rows}
    for rid in df.head(5).request_id:
        r, prof, st = lookup[rid]
        curve = F.build_curve(st)
        tdate = curve.trough_date()
        target = float(r.amount_safe_to_pay) + float(prof.minimum_balance_to_keep)
        print(f"\n--- {rid} ({r.user_id}) request_date={r.request_date.date()} ---")
        print(f"    target={target:,.2f}  predicted={curve.trough():,.2f}  "
              f"error={curve.trough() - target:+,.2f}  trough_date={tdate.date()} "
              f"(day {(tdate - st.request_date).days})")
        print(f"    opening={st.opening_balance:,.2f}  minimum={st.minimum_balance:,.2f}")
        print(f"    variable/day={sum(st.variable_daily.values()):,.2f} -> "
              f"90d {sum(st.variable_daily.values()) * 90:,.2f}")
        print("    income series:")
        for x in st.recurring:
            if x.direction == "credit":
                n = len(x.occurrences(st.request_date, st.horizon_end))
                print(f"      {x.amount:>14,.2f} x{n} every {x.freq_days}d  {x.description}")
        print("    largest expense series:")
        debits = sorted((x for x in st.recurring if x.direction == "debit"),
                        key=lambda z: -z.amount)[:5]
        for x in debits:
            n = len(x.occurrences(st.request_date, st.horizon_end))
            print(f"      {x.amount:>14,.2f} x{n} every {x.freq_days}d  {x.description}")
        if st.explicit:
            print("    explicit rows:")
            for when, signed, eid in sorted(st.explicit):
                print(f"      {when.date()} {signed:>14,.2f}  {eid}")


if __name__ == "__main__":
    main()
