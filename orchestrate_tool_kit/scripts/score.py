"""Score predictions against the labelled rows, per column, with a regression gate.

    python scripts/score.py --truth labelled.csv --pred predictions.csv --config score_config.json
                            [--tag run_name] [--set-pin]

Truth and predictions may be CSV, JSON (a list of objects) or JSONL; list values are
joined with "|" so they score as sets.

Column types (see templates/score_config.example.json):
  category   accuracy + macro-F1; misses labelled by direction if "order" is given
  number     hit if |p-t| <= max(abs_tol, rel_tol*|t|); plus MAE, RMSE and MAPE (lower is
             better); also the hit rate against any "alt_denominator" column, labelled as
             flattering (it forgives misses on small truths)
  date       exact match; misses labelled EARLY / LATE / MISSING / EXTRA
  set        order-free tokens split on "sep" (multi-label); exact-set hits + micro-F1 over tokens
  exact      string equality after strip
  similarity mean difflib ratio (free text)

Each run writes runs/<tag>.json. --set-pin makes it the baseline; later runs exit
with status 2 if any metric is worse than the pin (lower-is-better metrics included).
Standard library only.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tk_io import read_keyed  # noqa: E402


def num(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None


def norm_token(tok: str) -> str:
    return ":".join(f"{float(b):.2f}" if re.fullmatch(r"-?\d+(\.\d+)?", b) else b for b in tok.strip().split(":"))


def macro_f1(pairs: list[tuple[str, str]]) -> float:
    labels = {t for t, _ in pairs} | {p for _, p in pairs}
    f1s = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in pairs)
        fp = sum(t != lab and p == lab for t, p in pairs)
        fn = sum(t == lab and p != lab for t, p in pairs)
        prec, rec = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def judge(spec: dict, t: str, p: str) -> tuple[bool, str]:
    """-> (hit, miss label)."""
    kind = spec["type"]
    if kind == "category":
        if t == p:
            return True, ""
        order = spec.get("order")
        if order and t in order and p in order:
            return False, "TOO HIGH" if order.index(p) > order.index(t) else "TOO LOW"
        return False, f"{t} -> {p}"
    if kind == "number":
        tv, pv = num(t), num(p)
        if tv is None or pv is None:
            return False, "NOT A NUMBER" if pv is None else "NO TRUTH"
        ok = abs(pv - tv) <= max(spec.get("abs_tol", 0.0), spec.get("rel_tol", 0.0) * abs(tv))
        return ok, "" if ok else ("OVER" if pv > tv else "UNDER")
    if kind == "date":
        if t == p:
            return True, ""
        if not p or not t:
            return False, "MISSING" if not p else "EXTRA"
        return False, "LATE" if date.fromisoformat(p[:10]) > date.fromisoformat(t[:10]) else "EARLY"
    if kind == "set":
        sep = spec.get("sep", "|")
        ts, ps = ({norm_token(x) for x in s.split(sep) if x.strip()} for s in (t, p))
        if ts == ps:
            return True, ""
        return False, "MISSING + EXTRA" if ts - ps and ps - ts else ("MISSING" if ts - ps else "EXTRA")
    if kind == "exact":
        return t == p, "" if t == p else "DIFFERENT"
    raise SystemExit(f"unknown column type {kind!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="latest")
    ap.add_argument("--set-pin", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    key = cfg["key"]
    truth, pred = read_keyed(a.truth, key), read_keyed(a.pred, key)
    ids = [i for i in truth if i in pred]
    if missing := [i for i in truth if i not in pred]:
        print(f"MISSING predictions for {len(missing)} rows, e.g. {missing[:5]}")
    if not ids:
        raise SystemExit(f"no id in {a.pred} matches {a.truth} on '{key}': nothing to score")
    n, metrics, misses, lower_better = len(ids), {}, {}, set()

    for col, spec in cfg["columns"].items():
        pairs = [(truth[i][col], pred[i].get(col, "")) for i in ids]
        if spec["type"] == "similarity":
            metrics[col] = round(sum(difflib.SequenceMatcher(None, t, p).ratio() for t, p in pairs) / max(n, 1), 4)
            continue
        verdicts = [judge(spec, t, p) for t, p in pairs]
        metrics[col] = sum(ok for ok, _ in verdicts)
        misses[col] = Counter(lab for ok, lab in verdicts if not ok)
        if spec["type"] == "category":
            metrics[f"{col} macro_f1"] = round(macro_f1(pairs), 4)
        if spec["type"] == "number" and (alt := spec.get("alt_denominator")):
            within = sum(abs((num(p) or 0) - (num(t) or 0)) <= spec.get("rel_tol", 0.01) * (num(truth[i][alt]) or 0)
                         for i, (t, p) in zip(ids, pairs))
            metrics[f"{col} within tol of {alt} (flattering)"] = within
        if spec["type"] == "number":
            errs = [(num(p), num(t)) for t, p in pairs if num(t) is not None and num(p) is not None]
            if errs:
                metrics[f"{col} MAE"] = round(sum(abs(p - t) for p, t in errs) / len(errs), 4)
                metrics[f"{col} RMSE"] = round((sum((p - t) ** 2 for p, t in errs) / len(errs)) ** 0.5, 4)
                rel = [abs(p - t) / abs(t) for p, t in errs if t]
                if rel:
                    metrics[f"{col} MAPE"] = round(sum(rel) / len(rel), 4)
                lower_better |= {f"{col} MAE", f"{col} RMSE", f"{col} MAPE"}
        if spec["type"] == "set":
            sep = spec.get("sep", "|")
            tp = fp = fn = 0
            for t, p in pairs:
                ts, ps = ({norm_token(x) for x in s.split(sep) if x.strip()} for s in (t, p))
                tp, fp, fn = tp + len(ts & ps), fp + len(ps - ts), fn + len(ts - ps)
            prec, rec = tp / (tp + fp) if tp + fp else 1.0, tp / (tp + fn) if tp + fn else 1.0
            metrics[f"{col} micro_f1"] = round(2 * prec * rec / (prec + rec) if prec + rec else 0.0, 4)

    print(f"{'metric':52}{'value':>10}   (n={n})")
    for k, v in metrics.items():
        shown = f"{v}/{n}" if isinstance(v, int) else f"{v}" + ("  (lower is better)" if k in lower_better else "")
        print(f"{k:52}{shown:>10}   " + ", ".join(f"{lab}: {c}" for lab, c in misses.get(k, Counter()).most_common()))

    runs = Path(cfg.get("runs_dir", "runs"))
    runs.mkdir(exist_ok=True)
    (runs / f"{a.tag}.json").write_text(json.dumps({"n": n, "metrics": metrics}, indent=2), encoding="utf-8")
    worse_than = lambda k, new, old: new > old if k in lower_better else new < old  # noqa: E731
    pin = runs / "pinned.json"
    if a.set_pin:
        pin.write_text(json.dumps({"tag": a.tag, "n": n, "metrics": metrics}, indent=2), encoding="utf-8")
        print(f"pinned {a.tag}")
        return
    if pin.exists():
        base = json.loads(pin.read_text(encoding="utf-8"))
        old = base["metrics"]
        worse = [f"{k}: {old[k]} -> {v}" for k, v in metrics.items() if k in old and worse_than(k, v, old[k])]
        better = [k for k, v in metrics.items() if k in old and worse_than(k, old[k], v)]
        print(f"\nvs pinned '{base['tag']}': {len(better)} better, {len(worse)} worse")
        for w in worse:
            print("  REGRESSION", w)
        if worse:
            sys.exit(2)


if __name__ == "__main__":
    main()
