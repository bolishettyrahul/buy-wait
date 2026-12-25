"""One row reader for every toolkit script: CSV/TSV, JSON (list or {id: obj}), JSONL,
and Excel/Parquet when pandas is installed. Every value comes back as a string;
lists are joined with "|" so list-valued fields compare as sets."""
from __future__ import annotations

import csv
import json
from pathlib import Path


def as_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, list):
        return "|".join(as_text(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, sort_keys=True)
    if isinstance(v, bool):
        return str(v).lower()
    return str(v).strip()


def read_rows(path: str | Path, key: str | None = None) -> list[dict[str, str]]:
    p = Path(path)
    ext = p.suffix.lower()
    if ext in {".json", ".jsonl", ".ndjson"}:
        text = p.read_text(encoding="utf-8")
        recs = json.loads(text) if ext == ".json" else [json.loads(x) for x in text.splitlines() if x.strip()]
        if isinstance(recs, dict):  # {"id1": {...}, "id2": {...}}
            recs = [{key or "id": k, **v} for k, v in recs.items()]
    elif ext in {".xlsx", ".xls", ".parquet"}:
        import pandas as pd  # optional dependency
        df = pd.read_parquet(p) if ext == ".parquet" else pd.read_excel(p, dtype=str)
        recs = df.astype(object).where(df.notna(), "").to_dict("records")
    else:
        with open(p, encoding="utf-8", newline="") as f:
            recs = list(csv.DictReader(f, delimiter="\t" if ext == ".tsv" else ","))
    return [{str(k): as_text(v) for k, v in r.items()} for r in recs]


def read_keyed(path: str | Path, key: str) -> dict[str, dict[str, str]]:
    rows = read_rows(path, key)
    missing = [i for i, r in enumerate(rows) if key not in r]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} rows have no '{key}' field (first at row {missing[0]})")
    return {r[key]: r for r in rows}
