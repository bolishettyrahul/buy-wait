"""Buy or Wait? - entry point.

    python code/main.py                 predict dataset/requests.csv -> output.csv
    python code/main.py --samples       predict the 25 labelled samples (scoring)

The final run is pure computation: all message/image evidence is read from
cache/evidence.jsonl, so no API calls happen here and the output is reproducible.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import changes as C
import decide as D
import fx
import io_layer
import render as R
from extract import cache as EC
import state as S
import verify as V

ROOT = Path(__file__).resolve().parent.parent


def predict_one(data, rates, request, evidence_by_user, image_amounts) -> dict:
    profile = data.profile(request.user_id)
    st = S.build_state(data, rates, request.user_id, request.request_date,
                       evidence=evidence_by_user.get(request.user_id),
                       image_amounts=image_amounts)
    options = data.request_options(request.request_id)
    decision = D.decide(st, request, profile, options)

    currency = profile.home_currency
    explanation = R.explain(decision, st, request, currency, profile)

    return {
        "request_id": request.request_id,
        "amount_safe_to_pay": R.fmt_safe_amount(decision.amount_safe_to_pay),
        "affordability_status": decision.affordability_status,
        "recommended_payment_method": decision.recommended_payment_method,
        "payment_plan": R.format_plan(decision.payments),
        "earliest_date_for_full_payment": (
            decision.earliest_date.strftime("%Y-%m-%d") if decision.earliest_date is not None else ""
        ),
        "spending_changes_needed": C.format_changes(decision.changes),
        "decision_explanation": explanation,
    }


def run(use_samples: bool, data=None) -> tuple[pd.DataFrame, io_layer.Dataset]:
    data = data if data is not None else io_layer.load()
    rates = fx.FxTable(data.rates)
    requests = data.samples if use_samples else data.requests
    # Cached LLM extraction when present, deterministic stub otherwise. The
    # scoring run never calls an API, so a provider outage cannot break it.
    evidence = EC.evidence_for(data.messages)
    images = EC.load_image_amounts()
    rows = [predict_one(data, rates, r, evidence, images) for r in requests.itertuples()]
    return pd.DataFrame(rows, columns=V.COLUMNS), data


def main() -> None:
    parser = argparse.ArgumentParser(description="Buy or Wait? predictions")
    parser.add_argument("--samples", action="store_true", help="predict the labelled samples")
    parser.add_argument("--out", default=None, help="output path")
    args = parser.parse_args()

    # One load per invocation: run() returns the dataset it used.
    output, data = run(args.samples)
    if args.samples:
        cols = [
            "request_id", "user_id", "request_date", "request_type", "requested_amount",
            "desired_completion_date", "allows_partial_payment", "request_text",
        ]
        data = dataclasses.replace(data, requests=data.samples[cols])
    V.assert_clean(output, data)

    path = Path(args.out) if args.out else (ROOT / ("output_samples.csv" if args.samples else "output.csv"))
    output.to_csv(path, index=False)
    print(f"wrote {len(output)} rows -> {path}")


if __name__ == "__main__":
    main()
