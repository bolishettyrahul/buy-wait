"""Tests for the four "leak" fixes (walkthrough.md Phase 2).

The shipped regression_suite.py asserts that each fix is PRESENT. These assert
that each fix is CORRECT, which is a different question and the one that catches
the two defects the present-tense tests walk past:

  * regression_suite test 2 is named "double-count invariant" but only checks the
    explicit-vs-recurring path that _reconcile_duplicates already owns. It says
    nothing about the new stop/reduce path, where the double-count actually is.
  * regression_suite test 5 asserts event_989 reaches the candidate pool. It never
    asserts that STOPPING it produces a saving that exists, so it passes while the
    credit it enables is fictitious.

    python code/evaluation/leak_test.py

Leak A - variable-spend winsorization      : L1-L4
Leak B - variable/recurring single-owner   : L5-L7
Leak C - multilingual salary extraction    : L8-L10
Leak D - flexible non-recurring events     : L11-L14
"""
from __future__ import annotations

import copy
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import forecast as F  # noqa: E402
import fx as FX  # noqa: E402
import io_layer  # noqa: E402
import state as S  # noqa: E402
from extract import cache as EC  # noqa: E402
from extract.contract import Evidence  # noqa: E402
from extract.run_extract import _sanity_check_extraction  # noqa: E402
from extract.stub import extract as stub_extract  # noqa: E402

PASS, FAIL = [], []


def check(name: str, got, want, tol=1e-6):
    if isinstance(want, bool) or isinstance(want, str) or want is None:
        ok = got == want
    else:
        ok = abs(float(got) - float(want)) <= tol
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<62} got={got!r} want={want!r}")


def check_true(name: str, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name:<62} {detail}")


def _states(data, rates, evidence, images, limit=None):
    """(request_row, state) for each labelled sample."""
    for r in list(data.samples.itertuples())[:limit]:
        yield r, S.build_state(data, rates, r.user_id, r.request_date,
                               evidence=evidence.get(r.user_id), image_amounts=images)


# --- Leak A: winsorization ----------------------------------------------------

def _winsorize(values: np.ndarray, k: float = 3.0) -> np.ndarray:
    """Mirror of the production rule in state.build_state."""
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    return np.minimum(values, med + k * mad) if mad > 0 else values


def leak_a() -> None:
    print("\n--- Leak A: variable-spend winsorization ---")

    # L1: a single spike is capped, and the cap is the only thing that moves.
    clean = np.array([1000.0, 1100.0, 900.0, 1050.0, 950.0])
    spiked = np.append(clean, 41272.0)
    w = _winsorize(spiked)
    check("L1a spike is capped below its raw value", float(w.max()) < 41272.0, True)
    check("L1b the five normal values are untouched",
          float(np.abs(np.sort(w)[:5] - np.sort(clean)).max()), 0.0)

    # L2: winsorizing must not move the median - that is what makes it robust
    # rather than a rescale of the whole series.
    check("L2 median unchanged by winsorization",
          float(np.median(w)), float(np.median(spiked)))

    # L3: a series with no outlier must pass through untouched. A cap that
    # trimmed ordinary spending would understate burn and inflate safety.
    w_clean = _winsorize(clean)
    check("L3 clean series unchanged", float(np.abs(w_clean - clean).max()), 0.0)

    # L4: MAD == 0 (all values identical) must not cap every value to the
    # median; production guards this with `if mad > 0`.
    flat = np.array([500.0] * 6)
    check("L4 zero-MAD series unchanged", float(np.abs(_winsorize(flat) - flat).max()), 0.0)


# --- Leak B: single ownership -------------------------------------------------

def leak_b(data, rates, evidence, images) -> None:
    print("\n--- Leak B: variable vs recurring single ownership ---")

    # L5: no variable-pool category may also be a recurring series. This is the
    # whole point of the fix - the same merchant spend cannot be charged twice.
    offenders = []
    for r, st in _states(data, rates, evidence, images):
        for series in st.recurring:
            if series.category in io_layer.VARIABLE_CATEGORIES:
                offenders.append((r.request_id, series.category, series.description))
    check("L5 no recurring series in a variable category", len(offenders), 0)
    for row in offenders[:5]:
        print("       ", row)

    # L6: every pooled variable rate must be positive. A zero rate means the
    # pool was emptied by the ownership rule without the spend moving anywhere
    # else, which silently under-forecasts.
    nonpositive = [(r.request_id, cat, v)
                   for r, st in _states(data, rates, evidence, images)
                   for cat, v in st.variable_daily.items() if v <= 0]
    check("L6 every pooled variable rate is positive", len(nonpositive), 0)

    # L7: winsorization may only ever LOWER the burn estimate, never raise it.
    raised = []
    for r, st in _states(data, rates, evidence, images, limit=10):
        events = data.user_events(r.user_id)
        hist = events[(events.settlement_date < r.request_date)
                      & (events.settlement_date
                         >= r.request_date - pd.Timedelta(days=S.LOOKBACK_DAYS))
                      & (events.status == "settled") & (events.amount.notna())]
        for cat, rate in st.variable_daily.items():
            rows = hist[(hist.category == cat) & (hist.direction == "debit")]
            if len(rows) < 4 or rows.currency.nunique() != 1:
                continue
            if rows.currency.iloc[0] != st.home_currency:
                continue  # compare only where no FX conversion is involved
            dates = rows.settlement_date.sort_values()
            period = float((dates.max() - dates.min()).days)
            gaps = dates.diff().dt.days.dropna()
            period += float(gaps.median()) if len(gaps) else 0.0
            raw_rate = float(rows.amount.sum()) / max(1.0, period)
            if rate > raw_rate + 1e-6:
                raised.append((r.request_id, cat, round(rate, 2), round(raw_rate, 2)))
    check("L7 winsorized rate never exceeds the raw rate", len(raised), 0)
    for row in raised[:5]:
        print("       ", row)


# --- Leak C: multilingual salary extraction -----------------------------------

def leak_c(data) -> None:
    print("\n--- Leak C: multilingual salary extraction ---")
    texts = data.messages.set_index("message_id").message_text

    # L8: the Indonesian confirmed-base-salary template must yield the figure.
    ev = stub_extract("message_08", "user_11", texts.loc["message_08"])
    check("L8a Indonesian 'gaji pokok' -> salary intent",
          ev.intent in ("salary_increase", "first_salary", "salary_resumes"), True)
    check("L8b Indonesian 'gaji pokok' amount", ev.amount, 38760000.0)
    check("L8c Indonesian 'gaji pokok' currency", ev.currency, "IDR")

    # L9: THE REGRESSION THAT MATTERS. The live model originally answered
    # commission_pending / None for message_08 - it saw the unapproved-commission
    # clause and dropped the confirmed salary. _sanity_check_extraction exists to
    # catch exactly that, so it must fire on that input. It currently triggers
    # only on insufficient_information, or on a salary intent with a null amount,
    # so the real failure mode walks straight through it.
    original = Evidence(source_id="message_08", user_id="user_11",
                        intent="commission_pending", amount=None,
                        raw={"extractor": "llm"})
    rescued = _sanity_check_extraction(original, texts.loc["message_08"])
    check_true("L9 sanity check rescues a dropped confirmed salary",
               rescued.amount == 38760000.0,
               f"got intent={rescued.intent} amount={rescued.amount}")

    # L10: the guard must not fabricate. A message with no salary figure must
    # come back untouched, or the validator becomes its own hallucination source.
    benign = Evidence(source_id="message_07", user_id="user_10",
                      intent="insufficient_information", amount=None,
                      raw={"extractor": "llm"})
    untouched = _sanity_check_extraction(benign, texts.loc["message_07"])
    check("L10 sanity check invents nothing on a non-salary message",
          untouched.amount, None)


# --- Leak D: flexible non-recurring events ------------------------------------

def leak_d(data, rates, evidence, images) -> None:
    print("\n--- Leak D: flexible non-recurring events ---")

    # L11: the double-count fixed AT THE SOURCE. An event already projected as a
    # recurring series is stopped by zeroing that series; if it also sits in
    # flexible_events the saving is credited a second time. state.build_state now
    # excludes those, so the two pools are disjoint by construction.
    overlaps = []
    for r, st in _states(data, rates, evidence, images):
        both = {x.event_id for x in st.recurring} & set(st.flexible_events)
        if both:
            overlaps.append((r.request_id, sorted(both)[:3]))
    check("L11 recurring series and flexible_events are disjoint", len(overlaps), 0)
    for row in overlaps[:5]:
        print("       ", row)

    # L12: the measured double-count. Stopping a recurring flexible event must
    # give the same trough gain whether or not flexible_events is populated,
    # because removing the future occurrences is already the entire saving.
    worst, worst_row = 0.0, None
    for r, st in _states(data, rates, evidence, images):
        for series in st.flexible:
            if series.event_id not in st.flexible_events:
                continue
            bare = copy.copy(st)
            bare.flexible_events = {}
            with_fe = (F.build_curve(st, stopped={series.event_id}).trough()
                       - F.build_curve(st).trough())
            without = (F.build_curve(bare, stopped={series.event_id}).trough()
                       - F.build_curve(bare).trough())
            if abs(with_fe - without) > worst:
                worst = abs(with_fe - without)
                worst_row = (r.request_id, series.event_id)
            break
    check_true("L12 stopping a recurring flexible event credits once, not twice",
               worst <= 0.01, f"max excess credit {worst:,.2f} at {worst_row}")

    # L13: the invariant that actually matters. The candidate pool may over-
    # generate - it contains settled past dining rows that can never save
    # anything - but nothing that reaches output.csv may promise a saving the
    # forecaster does not deliver. A plan that says "stop X" and frees no cash
    # is a false promise to the user, and verify.py cannot catch it because the
    # plan arithmetic is still internally consistent.
    import verify as V
    out_path = pathlib.Path(__file__).resolve().parent.parent.parent / "output.csv"
    if not out_path.exists():
        check_true("L13 every emitted spending change frees real cash",
                   False, "output.csv missing; run main.py first")
    else:
        out = pd.read_csv(out_path).set_index("request_id")
        requests = data.requests.set_index("request_id")
        empty = []
        for rid, row in out.iterrows():
            text = str(row.spending_changes_needed)
            if text in ("none", "nan"):
                continue
            st = S.build_state(data, rates, requests.loc[rid, "user_id"],
                               requests.loc[rid, "request_date"],
                               evidence=evidence.get(requests.loc[rid, "user_id"]),
                               image_amounts=images)
            base = F.build_curve(st).trough()
            stopped, reduced = set(), {}
            for action in V.parse_changes(text):
                if action[0] == "stop":
                    stopped.add(action[1])
                else:
                    reduced[action[1]] = float(action[2])
            gain = F.build_curve(st, stopped=stopped, reduced=reduced).trough() - base
            if gain <= 0.01:
                empty.append((rid, text, round(gain, 2)))
        check("L13 every emitted spending change frees real cash", len(empty), 0)
        for row in empty[:5]:
            print("       ", row)

    # L14: the saving an emitted change books must never exceed the reduction it
    # actually represents. "Never touch a pooled variable category" would be the
    # tidier rule, but the dataset refutes it: request_11's own ground truth is
    # `reduce_to:event_989:665950` on a dining row. So the enforceable invariant
    # is the magnitude - credit at most (old amount - new amount), once.
    if out_path.exists():
        overcredited = []
        for rid, row in out.iterrows():
            text = str(row.spending_changes_needed)
            if text in ("none", "nan"):
                continue
            st = S.build_state(data, rates, requests.loc[rid, "user_id"],
                               requests.loc[rid, "request_date"],
                               evidence=evidence.get(requests.loc[rid, "user_id"]),
                               image_amounts=images)
            base = F.build_curve(st).trough()
            by_id = {x.event_id: x for x in st.recurring}
            budget = 0.0
            stopped, reduced = set(), {}
            for action in V.parse_changes(text):
                eid = action[1]
                if action[0] == "stop":
                    stopped.add(eid)
                    old = st.flexible_events.get(eid, (None, None, 0.0))[2] or (
                        by_id[eid].amount if eid in by_id else 0.0)
                    budget += old * max(1, len(by_id[eid].occurrences(
                        st.request_date, st.horizon_end)) if eid in by_id else 1)
                else:
                    reduced[eid] = float(action[2])
                    old = st.flexible_events.get(eid, (None, None, 0.0))[2] or (
                        by_id[eid].amount if eid in by_id else 0.0)
                    per = max(0.0, old - float(action[2]))
                    budget += per * max(1, len(by_id[eid].occurrences(
                        st.request_date, st.horizon_end)) if eid in by_id else 1)
            gain = F.build_curve(st, stopped=stopped, reduced=reduced).trough() - base
            if gain > budget + 0.01:
                overcredited.append((rid, text, round(gain, 2), round(budget, 2)))
        check("L14 no change credits more than the reduction is worth",
              len(overcredited), 0)
        for row in overcredited[:5]:
            print("       ", row)


def main() -> None:
    data = io_layer.load()
    rates = FX.FxTable(data.rates)
    evidence = EC.evidence_for(data.messages)
    images = EC.load_image_amounts()

    print("=" * 78)
    print("LEAK FIX TESTS - do the walkthrough.md fixes behave CORRECTLY?")
    print("=" * 78)

    leak_a()
    leak_b(data, rates, evidence, images)
    leak_c(data)
    leak_d(data, rates, evidence, images)

    print(f"\n{'=' * 78}\npassed {len(PASS)}   failed {len(FAIL)}")
    if FAIL:
        print("FAILED:", ", ".join(FAIL))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
