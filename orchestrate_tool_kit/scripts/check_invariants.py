"""Run label-free invariants over every output row. Any violation is a guaranteed bug.

    python scripts/check_invariants.py --rules my_invariants.py --pred output.csv [--inputs requests.csv --key id]

`my_invariants.py` defines functions named rule_<name>(row, inp, ctx) that return
an error string or None (see templates/invariants.example.py). `inp` is the
matching input row when --inputs is given. Exit status 1 if anything fails, so
it can sit in a verification chain:  run && check_invariants && commit
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tk_io import read_rows as rows  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--inputs", default="")
    ap.add_argument("--key", default="id")
    ap.add_argument("--dataset-dir", default=".")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("rules", a.rules)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rules = {n[5:]: f for n, f in vars(mod).items() if n.startswith("rule_") and callable(f)}
    ctx = mod.load_context(Path(a.dataset_dir)) if hasattr(mod, "load_context") else None
    inputs = {r[a.key]: r for r in rows(a.inputs)} if a.inputs else {}
    pred = rows(a.pred)

    errors = []
    if inputs:
        ids = [r[a.key] for r in pred]
        if set(ids) != set(inputs) or len(ids) != len(set(ids)):
            errors.append(("<file>", "rows", f"{len(ids)} rows / {len(set(ids))} unique vs {len(inputs)} inputs"))
    for r in pred:
        for name, fn in rules.items():
            try:
                msg = fn(r, inputs.get(r.get(a.key, "")), ctx)
            except Exception as exc:  # a crashing rule is itself a finding
                msg = f"rule raised {type(exc).__name__}: {exc}"
            if msg:
                errors.append((r.get(a.key, "?"), name, msg))

    by_rule = Counter(rule for _, rule, _ in errors)
    print(f"{len(rules)} rules over {len(pred)} rows: {len(errors)} violations")
    for rule, k in by_rule.most_common():
        print(f"   {rule:36} {k}")
    for rid, rule, msg in errors[:25]:
        print(f"   [{rid}] {rule}: {msg}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
