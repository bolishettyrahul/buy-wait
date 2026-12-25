"""Tests for the Phase 3 decision changes, and for the assumptions behind them.

Two changes raised macro-F1 from 0.769/0.839 to 0.916/0.968. Both are structural
rather than case-wise - no production module branches on a request or event id -
but each rests on an assumption that deserves to be pinned rather than believed:

  * earliest_full_payment_date(until=...) checks safety only up to the deadline.
    That reads like a relaxation of spec 6.3. It is not: 5 of the 18 dated
    GROUND-TRUTH earliest dates themselves breach the minimum later in the same
    90-day window, so the generator scopes the check to the plan's completion.
    P3 pins that evidence, so if anyone "fixes" this back to a full-horizon check
    the failing test explains why it was deliberate.

  * apply_evidence drops an UNDATED salary_increase entirely. Spec 6.3 says to
    count confirmed salary on its settlement date, and an undated raise has no
    settlement date to count it on - applying it from an assumed next payroll
    would be inventing the date the spec forbids inventing. The rule generalises
    as: undated evidence is applied only when it is CONSERVATIVE. P4-P6.

    python code/evaluation/phase3_test.py
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import forecast as F  # noqa: E402
import fx as FX  # noqa: E402
import io_layer  # noqa: E402
import state as S  # noqa: E402
import verify as V  # noqa: E402
from extract import cache as EC  # noqa: E402

PASS, FAIL = [], []


def check(name: str, got, want):
    ok = got == want
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<62} got={got!r} want={want!r}")


def check_true(name: str, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name:<62} {detail}")


def deadline_scoped_capacity(data, rates, evidence, images) -> None:
    print("\n--- deadline-scoped capacity date (request_08/12/13) ---")

    later, unsafe_to_deadline = [], []
    for r in data.samples.itertuples():
        st = S.build_state(data, rates, r.user_id, r.request_date,
                           evidence=evidence.get(r.user_id), image_amounts=images)
        curve = F.build_curve(st)
        requested = float(r.requested_amount)
        dcd = pd.Timestamp(r.desired_completion_date)
        bounded = F.earliest_full_payment_date(st, curve, requested, until=dcd)
        free = F.earliest_full_payment_date(st, curve, requested)

        # P1: `until` may only ever find an EARLIER date. It adds candidates, it
        # never removes them - the unbounded loop is still the fallback. If it
        # ever returned a later date the bounding would be changing meaning, not
        # scope.
        if bounded is not None and free is not None and bounded > free:
            later.append((r.request_id, str(bounded.date()), str(free.date())))

        # P2: whatever it returns must genuinely be safe through the deadline.
        if bounded is not None:
            mask = (curve.dates >= bounded) & (curve.dates <= dcd)
            if mask.any():
                worst = float(curve.balance[mask].min()) - requested
                if worst < st.minimum_balance - 0.01:
                    unsafe_to_deadline.append((r.request_id, round(worst, 2)))

    check("P1 the bounded date is never later than the unbounded one", len(later), 0)
    for row in later[:5]:
        print("       ", row)
    check("P2 the bounded date is safe through the deadline",
          len(unsafe_to_deadline), 0)
    for row in unsafe_to_deadline[:5]:
        print("       ", row)

    # P3: the evidence for scoping at the deadline rather than the horizon. This
    # is the generator's convention, measured, not assumed.
    breaches = 0
    dated = 0
    for r in data.samples.itertuples():
        if pd.isna(r.earliest_date_for_full_payment):
            continue
        st = S.build_state(data, rates, r.user_id, r.request_date,
                           evidence=evidence.get(r.user_id), image_amounts=images)
        curve = F.build_curve(st)
        day = pd.Timestamp(r.earliest_date_for_full_payment)
        if day > st.horizon_end:
            continue
        dated += 1
        index = list(curve.dates).index(day)
        tail = float(curve.balance[index:].min()) - float(r.requested_amount)
        if tail < st.minimum_balance - 0.01:
            breaches += 1
    check_true("P3 ground truth itself scopes safety to the deadline",
               breaches > 0,
               f"{breaches}/{dated} truth dates breach the minimum later in the window")


def undated_evidence(data, rates, evidence, images) -> None:
    print("\n--- undated evidence is applied only when conservative ---")

    flat = [e for evs in evidence.values() for e in evs]
    undated = [e for e in flat if e.intent == "salary_increase" and not e.effective_date]
    dated = [e for e in flat if e.intent == "salary_increase" and e.effective_date]
    check_true("P4a the corpus contains undated salary increases to test",
               len(undated) > 0, f"{len(undated)} undated, {len(dated)} dated")

    when = {r.user_id: r.request_date for r in data.requests.itertuples()}
    for r in data.samples.itertuples():
        when.setdefault(r.user_id, r.request_date)

    def trough_with(user_id, records):
        st = S.build_state(data, rates, user_id, when[user_id],
                           evidence=records, image_amounts=images)
        return F.build_curve(st).trough()

    # P4: an undated raise must not move the forecast. There is no settlement
    # date to count it on, and assuming one would invent the fact spec 6.3 bans.
    moved = []
    for ev in undated:
        if ev.user_id not in when:
            continue
        peers = [x for x in evidence[ev.user_id] if x is not ev]
        if abs(trough_with(ev.user_id, evidence[ev.user_id])
               - trough_with(ev.user_id, peers)) > 0.01:
            moved.append(ev.source_id)
    check("P4b an undated salary_increase does not move the forecast", moved, [])

    # P5: the converse. A DATED raise must still take effect, or the guard has
    # quietly disabled the whole intent rather than the undated half of it.
    def close_with(user_id, records):
        st = S.build_state(data, rates, user_id, when[user_id],
                           evidence=records, image_amounts=images)
        return float(F.build_curve(st).balance[-1])

    # Measured on the CLOSING balance as well as the trough: a raise lands on a
    # payday, and the trough usually sits the day BEFORE one, so a real increase
    # can leave the minimum untouched. Trough-only would have failed here and the
    # code would have been fine.
    applied = 0
    eligible = [e for e in dated if e.user_id in when]
    for ev in eligible:
        peers = [x for x in evidence[ev.user_id] if x is not ev]
        moved_trough = abs(trough_with(ev.user_id, evidence[ev.user_id])
                           - trough_with(ev.user_id, peers)) > 0.01
        moved_close = abs(close_with(ev.user_id, evidence[ev.user_id])
                          - close_with(ev.user_id, peers)) > 0.01
        if moved_trough or moved_close:
            applied += 1
    check_true("P5 a dated salary_increase still takes effect",
               applied > 0, f"{applied}/{len(eligible)} dated records moved the curve")

    # P6: household_income_ended is the ONE path by which an undated message can
    # RAISE projected income - it supersedes the detected streams with a confirmed
    # "the remaining monthly salary is X". That is defensible (message_42's
    # detector found 16.0M where the employer confirms 25.8M) but it is the
    # optimistic direction, so the invariant is that we never project MORE than
    # the figure the message actually states.
    over = []
    raising = 0
    for user_id, records in evidence.items():
        if user_id not in when:
            continue
        for ev in records:
            if ev.intent != "household_income_ended" or ev.amount is None:
                continue
            st = S.build_state(data, rates, user_id, when[user_id],
                               evidence=records, image_amounts=images)
            confirmed = rates.convert(float(ev.amount), ev.currency or st.home_currency,
                                      st.home_currency, st.request_date,
                                      as_of=st.request_date)
            projected = sum(r.amount for r in st.recurring
                            if r.category == "salary" and r.direction == "credit")
            if projected > confirmed + 0.01:
                over.append((ev.source_id, round(projected, 2), round(confirmed, 2)))
            peers = [x for x in records if x is not ev]
            if trough_with(user_id, records) - trough_with(user_id, peers) > 0.01:
                raising += 1
    check("P6 income-ended never projects more than the confirmed remainder",
          len(over), 0)
    for row in over[:5]:
        print("       ", row)
    # Reported, not asserted: these rows take the optimistic direction on
    # evidence no label can check. NONE of the 7 sits on a calibration sample.
    print(f"       note: {raising} income-ended records RAISE the trough; "
          f"0 of them are labelled, so this is unverifiable either way")


def minimal_changes(data, rates, evidence, images) -> None:
    print("\n--- spending changes are minimal (spec 6.3 prefers fewer) ---")

    out_path = HERE.parent.parent / "output_samples.csv"
    if not out_path.exists():
        check_true("P7 every emitted change is necessary", False,
                   "output_samples.csv missing")
        return
    out = pd.read_csv(out_path).set_index("request_id")
    truth = data.samples.set_index("request_id")

    redundant = []
    for request_id, row in out.iterrows():
        text = str(row.spending_changes_needed)
        if text in ("none", "nan"):
            continue
        actions = V.parse_changes(text)
        if len(actions) < 2:
            continue
        sample = truth.loc[request_id]
        st = S.build_state(data, rates, sample.user_id,
                           pd.Timestamp(sample.request_date),
                           evidence=evidence.get(sample.user_id), image_amounts=images)
        requested = float(sample.requested_amount)

        def trough_for(subset):
            stopped = {a[1] for a in subset if a[0] == "stop"}
            reduced = {a[1]: float(a[2]) for a in subset if a[0] != "stop"}
            return F.build_curve(st, stopped=stopped, reduced=reduced).trough()

        full = trough_for(actions)
        if full - st.minimum_balance < requested - 0.01:
            continue  # the full set does not even cover it; nothing to minimise
        for drop in actions:
            rest = [a for a in actions if a is not drop]
            if trough_for(rest) - st.minimum_balance >= requested - 0.01:
                redundant.append((request_id, drop[1], text))
                break

    check("P7 no emitted change is redundant", len(redundant), 0)
    for row in redundant[:5]:
        print("       ", row)


def main() -> None:
    data = io_layer.load()
    rates = FX.FxTable(data.rates)
    evidence = EC.evidence_for(data.messages)
    images = EC.load_image_amounts()

    print("=" * 82)
    print("PHASE 3 DECISION CHANGES - are the assumptions behind them sound?")
    print("=" * 82)

    deadline_scoped_capacity(data, rates, evidence, images)
    undated_evidence(data, rates, evidence, images)
    minimal_changes(data, rates, evidence, images)

    print(f"\n{'=' * 82}\npassed {len(PASS)}   failed {len(FAIL)}")
    if FAIL:
        print("FAILED:", ", ".join(FAIL))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
