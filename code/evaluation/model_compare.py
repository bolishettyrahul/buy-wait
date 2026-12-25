"""Head-to-head: run the full message extraction on several Bedrock models.

    python code/evaluation/model_compare.py [model ...]

Each model gets the exact production path (batches of 10, strict schema,
validator, one retry with the error fed back, stub fallback). Its evidence goes
to cache/model_compare/<model>.jsonl - the production cache/evidence.jsonl is
never touched - and is then scored end to end on the 25 labelled samples, next
to the current cache as the baseline.

HARD SPEND CAP: every call is priced from llm.PRICING and added to a persistent
ledger (cache/model_compare/spend.json) that spans all runs of this script.
Before each call the worst case is projected; if it could cross CAP_USD the
script flags it and stops. A model with no known price is refused.
"""
from __future__ import annotations

import collections
import json
import pathlib
import shutil
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import io_layer  # noqa: E402
import main as M  # noqa: E402
from extract import cache as EC  # noqa: E402
from extract import llm  # noqa: E402
from extract.contract import PROMPT_VERSION, RESPONSE_SCHEMA  # noqa: E402
from extract.prompts import MESSAGE_SYSTEM  # noqa: E402
from extract.run_extract import BATCH_SIZE, _render_batch, _validate_batch  # noqa: E402
from extract.stub import extract as stub_extract  # noqa: E402
from score import macro_f1  # noqa: E402

CAP_USD = 2.00
# Spent before this script existed: endpoint probes and 2-message extractions
# on 2026-10-21, ~16k tokens at <= $3.20/M output. Rounded up.
PRIOR_PROBES_USD = 0.03
WORST_CALL_TOKENS = (3_500, 6_000)   # in, out - a reasoning model can run long

OUT_DIR = llm.CACHE_DIR / "model_compare"
SPEND_FILE = OUT_DIR / "spend.json"
BASELINE = EC.LEDGER_FILE            # production cache, read-only here

DEFAULT_MODELS = [
    "deepseek.v3.2",
    "qwen.qwen3-235b-a22b-2507",
    "zai.glm-5",
    "mistral.mistral-large-3-675b-instruct",
    "moonshotai.kimi-k2.5",
    "minimax.minimax-m2.5",
]


class CapReached(RuntimeError):
    pass


class Spend:
    def __init__(self) -> None:
        self.data = (json.loads(SPEND_FILE.read_text(encoding="utf-8")) if SPEND_FILE.exists()
                     else {"cap_usd": CAP_USD, "spent_usd": PRIOR_PROBES_USD,
                           "by_model": {"prior_probes_estimate": PRIOR_PROBES_USD}})

    @property
    def spent(self) -> float:
        return self.data["spent_usd"]

    def guard(self, model: str) -> None:
        if model not in llm.PRICING:
            raise CapReached(f"{model} has no price in llm.PRICING; refusing to spend blind")
        rate_in, rate_out = llm.PRICING[model]
        worst = (WORST_CALL_TOKENS[0] * rate_in + WORST_CALL_TOKENS[1] * rate_out) / 1e6
        if self.spent + worst > CAP_USD:
            raise CapReached(f"spent ${self.spent:.4f}; next {model} call could add "
                             f"${worst:.4f} and cross the ${CAP_USD:.2f} cap")

    def add(self, model: str, cost: float) -> None:
        self.data["spent_usd"] = round(self.spent + cost, 6)
        self.data["by_model"][model] = round(self.data["by_model"].get(model, 0.0) + cost, 6)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        SPEND_FILE.write_text(json.dumps(self.data, indent=2), encoding="utf-8")


def ledger_path(model: str) -> pathlib.Path:
    return OUT_DIR / f"{model}.jsonl"


def extract_with(model: str, rows: list, spend: Spend) -> dict:
    """Production extraction loop for one model. Returns run stats."""
    budget = llm.Budget(max_calls=60, max_cost_usd=CAP_USD, command=f"compare:{model}")
    stats = collections.Counter()
    out, latency = [], 0.0
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        user_msg, evidence, problem = _render_batch(batch), None, ""
        for attempt in (1, 2):
            spend.guard(model)
            prompt = user_msg if attempt == 1 else (
                f"{user_msg}\n\nYour previous answer was REJECTED: {problem}\n"
                f"Return a corrected JSON object with exactly {len(batch)} results.")
            before = len(budget.records)
            try:
                parsed, _ = llm.bedrock_json(MESSAGE_SYSTEM, prompt, RESPONSE_SCHEMA,
                                             f"compare[{batch[0].message_id}]", budget, model=model)
                evidence = _validate_batch(parsed, batch, model)
            except Exception as exc:
                problem = f"{type(exc).__name__}: {exc}"[:200]
                stats["failed_attempts"] += 1
            for rec in budget.records[before:]:
                spend.add(model, rec.cost_usd)
                latency += rec.latency_s
            if evidence is not None:
                break
            time.sleep(1.0)
        if evidence is None:
            stats["fallback_msgs"] += len(batch)
            evidence = []
            for row in batch:
                ev = stub_extract(row.message_id, row.user_id, row.message_text)
                ev.raw = {"extractor": "stub_fallback", "error": problem}
                evidence.append(ev)
        out.extend(evidence)
        print(f"  {model}: {len(out)}/{len(rows)}  spent so far ${spend.spent:.4f}", flush=True)

    shutil.copyfile(BASELINE, ledger_path(model))   # carries the image half across
    EC.LEDGER_FILE = ledger_path(model)
    try:
        EC.save_messages(out, meta={"provider": "bedrock", "model": model,
                                    "prompt_version": PROMPT_VERSION, "messages": len(out)})
    finally:
        EC.LEDGER_FILE = BASELINE
    recs = budget.records
    return {"calls": len(recs), "in_tok": sum(r.input_tokens for r in recs),
            "out_tok": sum(r.output_tokens for r in recs),
            "cost": sum(r.cost_usd for r in recs), "latency_s": latency,
            "failed_attempts": stats["failed_attempts"], "fallback_msgs": stats["fallback_msgs"],
            "overrides": sum(1 for e in out if e.raw.get("extractor") == "deterministic_validator")}


def score_ledger(path: pathlib.Path) -> dict:
    EC.LEDGER_FILE = path
    try:
        truth = io_layer.load().samples.set_index("request_id")
        pred = M.run(use_samples=True)[0].set_index("request_id").loc[truth.index]
    finally:
        EC.LEDGER_FILE = BASELINE
    t, p = truth.affordability_status.astype(str), pred.affordability_status.astype(str)
    tm, pm = truth.recommended_payment_method.astype(str), pred.recommended_payment_method.astype(str)
    rel = (pred.amount_safe_to_pay.astype(float) - truth.amount_safe_to_pay.astype(float)).abs() \
        / truth.requested_amount.astype(float)
    te = truth.earliest_date_for_full_payment.fillna("").astype(str)
    pe = pred.earliest_date_for_full_payment.fillna("").astype(str)
    return {"status_f1": macro_f1(t, p)[0], "status_acc": (t == p).mean(),
            "method_f1": macro_f1(tm, pm)[0], "amt_1pct": int((rel < 0.01).sum()),
            "date_exact": int((te == pe).sum()),
            "plan_exact": int((truth.payment_plan.astype(str) == pred.payment_plan.astype(str)).sum())}


def intents(path: pathlib.Path) -> dict[str, tuple]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["source_id"]: (r["intent"], r.get("amount")) for r in rows if r.get("kind") == "message"}


def main(argv: list[str]) -> None:
    models = argv[1:] or DEFAULT_MODELS
    spend = Spend()
    print(f"cap ${CAP_USD:.2f}   already spent ${spend.spent:.4f}\n")
    rows = list(io_layer.load().messages.itertuples())
    runs: dict[str, dict] = {}
    stats_file = OUT_DIR / "stats.json"
    saved = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.exists() else {}

    for model in models:
        if ledger_path(model).exists() and model in saved:
            print(f"{model}: already extracted, reusing (no spend)")
            runs[model] = saved[model]
            continue
        try:
            runs[model] = saved[model] = extract_with(model, rows, spend)
            stats_file.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        except CapReached as exc:
            print(f"\n{'!' * 70}\n!!! BUDGET FLAG: {exc}\n!!! Stopped before {model} finished; "
                  f"its partial results are discarded.\n{'!' * 70}\n")
            break

    # Consensus intent across the models that finished: a model that disagrees
    # with the majority on many messages is the outlier, not necessarily wrong.
    per_model = {m: intents(ledger_path(m)) for m in runs}
    agree = {}
    for m, got in per_model.items():
        hits = n = 0
        for sid, (intent, _) in got.items():
            votes = collections.Counter(per_model[o][sid][0] for o in per_model if o != m)
            if votes:
                top, count = votes.most_common(1)[0]
                if count * 2 > len(per_model) - 1:   # strict majority of the others
                    n += 1
                    hits += intent == top
        agree[m] = hits / n if n else float("nan")

    print(f"\n{'=' * 118}")
    print(f"{'model':<40}{'status F1':>10}{'acc':>6}{'meth F1':>8}{'amt1%':>6}{'date':>5}{'plan':>5}"
          f"{'agree':>7}{'fallbk':>7}{'retry':>6}{'ovrd':>5}{'out tok':>8}{'secs':>6}{'cost':>8}")
    base = score_ledger(BASELINE)
    print(f"{'BASELINE (current cache, gpt-oss-20b)':<40}{base['status_f1']:>10.3f}{base['status_acc']:>6.2f}"
          f"{base['method_f1']:>8.3f}{base['amt_1pct']:>6}{base['date_exact']:>5}{base['plan_exact']:>5}")
    for m, r in runs.items():
        s = score_ledger(ledger_path(m))
        print(f"{m:<40}{s['status_f1']:>10.3f}{s['status_acc']:>6.2f}{s['method_f1']:>8.3f}"
              f"{s['amt_1pct']:>6}{s['date_exact']:>5}{s['plan_exact']:>5}{agree[m]:>7.1%}"
              f"{r['fallback_msgs']:>7}{r['failed_attempts']:>6}{r['overrides']:>5}"
              f"{r['out_tok']:>8}{r['latency_s']:>6.0f}{r['cost']:>8.4f}")
    print(f"\ntotal testing spend ${spend.spent:.4f} of ${CAP_USD:.2f} cap   ledger -> {SPEND_FILE}")


if __name__ == "__main__":
    main(sys.argv)
