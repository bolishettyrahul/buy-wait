"""Component scorecard.

Each component is scored in isolation so a weak end-to-end number can be traced
to the layer that caused it. Run before touching any layer:

    python code/evaluation/components.py
"""
from __future__ import annotations

import dataclasses
import inspect
import pathlib
import re
import subprocess
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import decide as D  # noqa: E402
import forecast as F  # noqa: E402
import fx as FX  # noqa: E402
import io_layer  # noqa: E402
import main as M  # noqa: E402
import render as R  # noqa: E402
import state as S  # noqa: E402
import taxonomy as T  # noqa: E402
import verify as V  # noqa: E402
from score import macro_f1  # noqa: E402
from extract import cache as EC  # noqa: E402
from extract.contract import (ALL_INTENTS, CONFIRMS_EXISTING_EVENT,  # noqa: E402
                              IMAGE_OWNED_INTENTS, NO_NEW_CASHFLOW,
                              RESTATES_ENGINE_RULE, ZERO_CASHFLOW_INTENTS)

ROWS: list[tuple[str, str, str, str, bool]] = []


def record(component: str, metric: str, result, target, ok: bool) -> None:
    ROWS.append((component, metric, str(result), str(target), ok))


def run_script(name: str) -> tuple[int, int]:
    """-> (passed, failed) from a sub-suite, without polluting stdout."""
    out = subprocess.run(
        [sys.executable, str(HERE / name)], capture_output=True, text=True, cwd=str(HERE.parent)
    )
    tail = [ln for ln in out.stdout.splitlines() if ln.startswith("passed ")]
    if not tail:
        return 0, 1
    parts = tail[-1].split()
    return int(parts[1]), int(parts[3])


def main() -> None:
    data = io_layer.load()
    rates = FX.FxTable(data.rates)
    evidence = EC.evidence_for(data.messages)
    images = EC.load_image_amounts()

    # ---------------- 1. FX ----------------
    p, f = run_script("fx_test.py")
    record("fx", "ladder assertions", f"{p}/{p + f}", "all pass", f == 0)

    # ---------------- 2. forecaster behaviour ----------------
    p, f = run_script("forecast_test.py")
    record("forecaster", "behaviour assertions", f"{p}/{p + f}", "all pass", f == 0)

    # ---------------- 3. decision layer ----------------
    p, f = run_script("decision_test.py")
    record("decision", "branch assertions", f"{p}/{p + f}", "all pass", f == 0)

    # ---------------- 4. verifier ----------------
    cols = ["request_id", "user_id", "request_date", "request_type", "requested_amount",
            "desired_completion_date", "allows_partial_payment", "request_text"]
    sample_data = dataclasses.replace(data, requests=data.samples[cols])
    truth_out = data.samples[V.COLUMNS].copy()
    violations = V.verify(truth_out, sample_data)
    record("verifier", "ground truth accepted", f"{len(violations)} violations", "0", not violations)

    mutations = {
        "safe > requested": lambda o: o.__setitem__("amount_safe_to_pay", o.amount_safe_to_pay * 10),
        "bad status enum": lambda o: o.__setitem__("affordability_status", "maybe"),
        "installment tampered": lambda o: o.__setitem__(
            "payment_plan", o.payment_plan.str.replace("68432", "68999")),
        "not_recommended w/ plan": lambda o: o.__setitem__(
            "payment_plan", o.payment_plan.where(
                o.recommended_payment_method != "not_recommended", "2025-01-01:10")),
        "non-flexible change": lambda o: o.__setitem__("spending_changes_needed", "stop:event_01"),
        "reduce wrong amount": lambda o: o.__setitem__(
            "spending_changes_needed", o.spending_changes_needed.str.replace("665950", "1")),
        "empty explanation": lambda o: o.__setitem__("decision_explanation", ""),
        "dropped row": lambda o: o.drop(index=o.index[0], inplace=True),
    }
    caught = 0
    for mutate in mutations.values():
        probe = truth_out.copy()
        mutate(probe)
        if V.verify(probe, sample_data):
            caught += 1
    record("verifier", "mutations caught", f"{caught}/{len(mutations)}",
           f"{len(mutations)}", caught == len(mutations))

    # ---------------- 5. message extractor ----------------
    flat = [e for evs in evidence.values() for e in evs]
    classified = sum(1 for e in flat if e.intent != "insufficient_information")
    record("messages", "coverage", f"{classified}/{len(flat)}", ">=98%",
           classified / max(1, len(flat)) >= 0.98)
    record("messages", "intents within closed enum",
           all(e.intent in ALL_INTENTS for e in flat), "True",
           all(e.intent in ALL_INTENTS for e in flat))

    # Slot completeness: an intent that names an amount must carry one.
    needs_amount = {"salary_increase", "salary_reduced_next", "salary_temporary", "first_salary",
                    "household_income_ended", "invoice_approved", "salary_foreign_currency",
                    "salary_plus_arrears", "salary_resumes"}
    need = [e for e in flat if e.intent in needs_amount]
    with_amount = [e for e in need if e.amount is not None]
    record("messages", "amount slot filled", f"{len(with_amount)}/{len(need)}", "100%",
           len(with_amount) == len(need))
    needs_date = {"first_salary", "salary_date_changed", "invoice_approved",
                  "salary_foreign_currency", "salary_resumes"}
    need_d = [e for e in flat if e.intent in needs_date]
    with_date = [e for e in need_d if e.effective_date]
    record("messages", "date slot filled", f"{len(with_date)}/{len(need_d)}", "100%",
           len(with_date) == len(need_d))

    # Injection defence: the scam probe must contribute no cash flow.
    scams = [e for e in flat if e.intent == "scam_ignore"]
    record("messages", "scam probes detected", len(scams), "2", len(scams) == 2)
    record("messages", "scam contributes zero cash",
           all(not e.is_cash for e in scams), "True", all(not e.is_cash for e in scams))
    record("messages", "zero-cashflow intents inert",
           all(not e.is_cash for e in flat if e.intent in ZERO_CASHFLOW_INTENTS), "True",
           all(not e.is_cash for e in flat if e.intent in ZERO_CASHFLOW_INTENTS))

    # ---------------- 5a. the evidence ledger ----------------
    # Both streams live in one JSONL file. These checks are what stop a partial or
    # half-migrated ledger shipping: a missing source degrades to the stub or the
    # verified cache silently, and the run would still produce 250 plausible rows.
    ledger = EC.read_ledger()
    msg_rows = [r for r in ledger if r["kind"] == "message"]
    img_rows = [r for r in ledger if r["kind"] == "image"]
    record("ledger", "message rows", f"{len(msg_rows)}/{len(data.messages)}",
           f"{len(data.messages)}", len(msg_rows) == len(data.messages))
    record("ledger", "image rows", f"{len(img_rows)}/{len(data.images)}",
           f"{len(data.images)}", len(img_rows) == len(data.images))
    record("ledger", "every source_id unique",
           len({r["source_id"] for r in ledger}), f"{len(ledger)}",
           len({r["source_id"] for r in ledger}) == len(ledger))
    record("ledger", "image rows name their event",
           sum(1 for r in img_rows if r.get("related_event_id")), f"{len(img_rows)}",
           all(r.get("related_event_id") for r in img_rows))
    # "Model-derived" includes the deterministic validator's corrections: those
    # start from the model's answer and are overridden only where the regex
    # extractor finds a confirmed salary the model dropped. What must never
    # appear is stub_fallback, which means the provider failed outright.
    derived = {"llm", "deterministic_validator"}
    by_model = sum(1 for r in msg_rows if r.get("raw", {}).get("extractor") in derived)
    record("ledger", "messages model-derived", f"{by_model}/{len(msg_rows)}",
           f"{len(msg_rows)}", by_model == len(msg_rows))
    overrides = sum(1 for r in msg_rows
                    if r.get("raw", {}).get("extractor") == "deterministic_validator")
    record("ledger", "deterministic validator overrides", overrides, "<=5", overrides <= 5)
    stubbed = sum(1 for r in msg_rows if r.get("raw", {}).get("extractor") == "stub_fallback")
    record("ledger", "no provider-failure fallbacks", stubbed, "0", stubbed == 0)

    # ---------------- 5b. spec 6.3 conflict precedence ----------------
    # Several intents contribute nothing because no branch handles them. That was
    # silence, not a rule, and silence cannot be reviewed. These checks state the
    # reason and fail if the data stops supporting it.
    by_event = data.events.set_index("event_id")

    def _links_to(intents, predicate):
        rows = [e for e in flat if e.intent in intents]
        ok = [e for e in rows
              if e.related_event_id in by_event.index
              and predicate(by_event.loc[e.related_event_id])]
        return len(ok), len(rows)

    # Rule 3 - "then a settled event". These confirm cash the event row already
    # carries, so a branch that applied them would double-count every one.
    ok, total = _links_to(CONFIRMS_EXISTING_EVENT,
                          lambda r: r.status == "settled" and pd.notna(r.amount))
    record("precedence", "confirming intents -> settled event with an amount",
           f"{ok}/{total}", "100%", ok == total and total > 0)

    # The image path owns these: the linked event's amount is blank on purpose.
    ok, total = _links_to(IMAGE_OWNED_INTENTS, lambda r: pd.isna(r.amount))
    record("precedence", "image-owned intents -> event with a blank amount",
           f"{ok}/{total}", "100%", ok == total and total > 0)

    # Rule 2 - "then newer records from the same source". Asserted, not assumed:
    # if a user ever gains a second message this stops being a no-op and the
    # ladder needs a tie-break, so the check fails loudly rather than silently.
    per_user = data.messages.groupby("user_id").size()
    record("precedence", "users with >1 message (rule 2 reachable)",
           int((per_user > 1).sum()), "0", int((per_user > 1).sum()) == 0)

    # The guard that stops this class of bug recurring: an intent may only be
    # cash-bearing if apply_evidence actually handles it.
    handled = set(re.findall(r'"([a-z_]+)"', inspect.getsource(S.apply_evidence)))
    unhandled_cash = sorted(i for i in ALL_INTENTS
                            if i not in handled and i not in NO_NEW_CASHFLOW)
    record("precedence", "cash-bearing intents all have a branch",
           ", ".join(unhandled_cash) or "none", "none", not unhandled_cash)

    # A rule-restating intent must stay figureless. If a future message ever
    # states an amount, this fails rather than letting the engine ignore it.
    rule_only = [e for e in flat if e.intent in RESTATES_ENGINE_RULE]
    figureless = [e for e in rule_only if e.amount is None and not e.related_event_id]
    record("precedence", "rule-restating intents carry no figure",
           f"{len(figureless)}/{len(rule_only)}", "100%",
           len(figureless) == len(rule_only) and rule_only)

    # Rule 1 - the outstanding bill the `failed` row would otherwise drop.
    retries = [e for e in flat if e.intent == "failed_debit_retry" and e.related_event_id]
    reserved = sum(1 for e in retries
                   if e.related_event_id in by_event.index
                   and by_event.loc[e.related_event_id].status == "failed")
    record("precedence", "failed debits reserved from the linked event",
           f"{reserved}/{len(retries)}", "100%", reserved == len(retries) and retries)

    # ---------------- 6. image extractor ----------------
    blanks = data.events[data.events.amount.isna()]
    resolved = sum(1 for e in blanks.event_id if e in images)
    record("images", "blank amounts resolved", f"{resolved}/{len(blanks)}",
           f"{len(blanks)}", resolved == len(blanks))
    record("images", "never silently zero",
           all(float(images[e]["amount"]) > 0 for e in images if not e.startswith("_")), "True",
           all(float(images[e]["amount"]) > 0 for e in images if not e.startswith("_")))
    foreign_img = [e for e in images if not e.startswith("_")
                   and images[e].get("currency") == "USD"]
    record("images", "foreign-currency reading kept", len(foreign_img), "1 (event_7307)",
           len(foreign_img) == 1)

    # ---------------- 7. salary taxonomy ----------------
    salary = data.events[(data.events.direction == "credit") & (data.events.category == "salary")]
    uncovered = {d for d in salary.description.unique() if d not in T._CLASS}
    record("taxonomy", "salary descriptions covered",
           f"{salary.description.nunique() - len(uncovered)}/{salary.description.nunique()}",
           "all", not uncovered)

    flexible = data.events[data.events.flexibility.isin(io_layer.FLEXIBLE)]
    record("taxonomy", "flexible descriptions (phrase table)",
           flexible.description.nunique(), "33", flexible.description.nunique() == 33)

    # ---------------- 8. option filter ----------------
    allreq = pd.concat([
        data.requests[["request_id", "request_date", "desired_completion_date"]],
        data.samples[["request_id", "request_date", "desired_completion_date"]],
    ])
    opts = data.options.merge(allreq, on="request_id")
    inst = opts[opts.payment_method == "installments"].copy()
    inst["last"] = inst.first_payment_date + pd.to_timedelta(
        (inst.number_of_payments - 1) * inst.payment_frequency_days, unit="D")
    feasible = inst[inst["last"] <= inst.desired_completion_date]
    record("options", "installments completing by deadline", len(feasible), "81", len(feasible) == 81)
    record("options", "requests with a feasible option",
           feasible.request_id.nunique(), "81", feasible.request_id.nunique() == 81)
    record("options", "feasible n always in {2,3}",
           sorted(feasible.number_of_payments.unique()), "[2, 3]",
           sorted(feasible.number_of_payments.unique()) == [2, 3])

    # ---------------- 9. forecaster ----------------
    troughs = []
    for r in data.samples.itertuples():
        prof = data.profile(r.user_id)
        st = S.build_state(data, rates, r.user_id, r.request_date,
                           evidence=evidence.get(r.user_id), image_amounts=images)
        curve = F.build_curve(st)
        if float(r.amount_safe_to_pay) >= float(r.requested_amount) - 1e-6:
            continue  # capped rows carry no trough information
        implied = float(r.amount_safe_to_pay) + float(prof.minimum_balance_to_keep)
        troughs.append(abs(curve.trough() - implied) / max(1.0, abs(implied)))
    med = float(pd.Series(troughs).median())
    within1 = sum(1 for t in troughs if t < 0.01)
    # DIAGNOSTIC ONLY - do not optimise this. The sweep showed trough APE is
    # ANTI-correlated with the scored labels: the config with the best median APE
    # (0.0215) scored macro-F1 sum 0.82, while the config we ship (APE 0.0425)
    # scores 1.47. Labels are threshold crossings, not averages.
    record("forecaster", "trough median APE (diagnostic)", f"{med:.4f}", "informational", True)
    record("forecaster", "trough within 1% (diagnostic)", f"{within1}/{len(troughs)}",
           "informational", True)

    # ---------------- 10. decision-boundary exposure (dup.md Test 5) ----------
    # Risk measurement, not a tuning knob: it reports how much of the dataset is
    # decided by forecast noise rather than by the user's finances.
    near = 0
    for r in data.requests.itertuples():
        st = S.build_state(data, rates, r.user_id, r.request_date,
                           evidence=evidence.get(r.user_id), image_amounts=images)
        requested = float(r.requested_amount)
        after = F.build_curve(st, extra_payments=[(r.request_date, requested)]).trough()
        if abs(after - st.minimum_balance) / max(1.0, requested) < 0.02:
            near += 1
    record("boundary", "eval rows within 2% of the line", f"{near}/{len(data.requests)}",
           "<=10% of rows", near <= 0.10 * len(data.requests))

    # ---------------- 11. renderer (true isolation) ----------------
    # Feed the renderer the GROUND-TRUTH decision so any mismatch is purely
    # template choice or wording, never forecast error leaking in.
    truth = data.samples.set_index("request_id")
    tmpl_ok = plan_ok = 0
    template_misses = []
    for rid in truth.index:
        row = truth.loc[rid]
        prof = data.profile(row.user_id)
        st = S.build_state(data, rates, row.user_id, row.request_date,
                           evidence=evidence.get(row.user_id), image_amounts=images)
        payments = V.parse_plan(row.payment_plan)
        changes = V.parse_changes(row.spending_changes_needed)
        earliest = (None if pd.isna(row.earliest_date_for_full_payment)
                    else pd.Timestamp(row.earliest_date_for_full_payment))
        gold = D.Decision(
            amount_safe_to_pay=float(row.amount_safe_to_pay),
            affordability_status=row.affordability_status,
            recommended_payment_method=row.recommended_payment_method,
            payments=payments, earliest_date=earliest, changes=changes or None,
            n_installments=len(payments) if row.recommended_payment_method == "installments" else 0,
            installment_amount=payments[0][1] if payments else 0.0,
        )
        if R.format_plan(payments) == str(row.payment_plan).strip():
            plan_ok += 1
        text = R.explain(gold, st, row, prof.home_currency, prof)
        if text.strip() == str(row.decision_explanation).strip():
            tmpl_ok += 1
        else:
            template_misses.append(rid)
    record("renderer", "plan formatting (gold inputs)", f"{plan_ok}/{len(truth)}",
           f"{len(truth)}", plan_ok == len(truth))
    record("renderer", "explanation text (gold inputs)", f"{tmpl_ok}/{len(truth)}",
           ">=23/25", tmpl_ok >= 23)
    if template_misses:
        print("  renderer template misses:", ", ".join(template_misses))

    # ---------------- 12. objective: the two scored categorical fields ----------
    truth_idx = data.samples.set_index("request_id")
    pred_e2e = M.run(use_samples=True)[0].set_index("request_id").loc[truth_idx.index]

    f1s = macro_f1(truth_idx.affordability_status.astype(str),
                   pred_e2e.affordability_status.astype(str))[0]
    f1m = macro_f1(truth_idx.recommended_payment_method.astype(str),
                   pred_e2e.recommended_payment_method.astype(str))[0]
    record("OBJECTIVE", "affordability_status macro-F1", f"{f1s:.3f}", ">=0.90", f1s >= 0.90)
    record("OBJECTIVE", "payment_method macro-F1", f"{f1m:.3f}", ">=0.90", f1m >= 0.90)

    # ---------------- 13. end-to-end contract ----------------
    full = M.run(use_samples=False)[0]
    record("pipeline", "rows produced", len(full), "250", len(full) == 250)
    record("pipeline", "invariant gate", f"{len(V.verify(full, data))} violations", "0",
           not V.verify(full, data))

    # ---------------- print ----------------
    width = max(len(r[1]) for r in ROWS) + 2
    print("=" * (34 + width))
    print("COMPONENT SCORECARD")
    print("=" * (34 + width))
    current = None
    for component, metric, result, target, ok in ROWS:
        if component != current:
            print()
            current = component
        print(f"  {'OK ' if ok else 'MISS'}  {component:<11} {metric:<{width}} "
              f"{result:<18} target={target}")
    failed = [r for r in ROWS if not r[4]]
    print("\n" + "=" * (34 + width))
    print(f"{len(ROWS) - len(failed)}/{len(ROWS)} component checks passing")
    if failed:
        print("\nATTENTION:")
        for component, metric, result, target, _ in failed:
            print(f"  {component}: {metric} = {result} (target {target})")


if __name__ == "__main__":
    main()
