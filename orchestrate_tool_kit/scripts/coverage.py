"""Scenario coverage: how often each scenario appears in the labelled vs the scored set.

    python scripts/coverage.py --scenarios my_scenarios.py --labelled samples.csv --scored requests.csv
                               [--key id]   # when the labelled file holds answers only:
                                            # its ids are looked up in --scored for the inputs

`my_scenarios.py` defines SCENARIOS = {"name": predicate(row, ctx) -> bool} and
optionally load_context(dataset_dir) -> ctx for joins (see
templates/scenarios.example.py). Scenarios with 0-1 labelled rows but many
scored rows are untested by the answer key: decide them from the spec's wording
and add them to the rule register as untested.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tk_io import read_rows as rows  # noqa: E402


def load_module(path: str):
    spec = importlib.util.spec_from_file_location("scenarios", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--labelled", required=True)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--dataset-dir", default=".")
    ap.add_argument("--key", default="", help="id column: evaluate labelled ids on their input rows from --scored")
    a = ap.parse_args()
    mod = load_module(a.scenarios)
    ctx = mod.load_context(Path(a.dataset_dir)) if hasattr(mod, "load_context") else None
    lab, sco = rows(a.labelled), rows(a.scored)
    if a.key:
        by_id = {r[a.key]: r for r in sco}
        missing = [r[a.key] for r in lab if r[a.key] not in by_id]
        if missing:
            raise SystemExit(f"{len(missing)} labelled ids not found in --scored, e.g. {missing[:3]}")
        lab = [{**by_id[r[a.key]], **r} for r in lab]
    print(f"{'scenario':40}{'labelled':>14}{'scored':>14}")
    for name, pred in mod.SCENARIOS.items():
        nl, ns = sum(bool(pred(r, ctx)) for r in lab), sum(bool(pred(r, ctx)) for r in sco)
        flag = "   <- barely tested: decide from the spec" if nl <= 1 and ns >= max(5, len(sco) // 50) else ""
        print(f"{name:40}{nl:>5} {nl / max(len(lab), 1):>6.0%}  {ns:>5} {ns / max(len(sco), 1):>6.0%}{flag}")


if __name__ == "__main__":
    main()
