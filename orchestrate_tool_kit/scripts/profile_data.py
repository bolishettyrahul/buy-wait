"""Profile every file in a dataset folder and write one markdown report.

    python scripts/profile_data.py <dataset_dir> [--out profile.md] [--max-rows 200000]

Handles CSV/TSV, JSON, JSONL, XML, logs/text, images; Excel and Parquet when pandas
(+ openpyxl / pyarrow) is installed; PDFs (pages, text layer vs scanned) when pypdf is.
Anything else is listed for manual inspection. For tables
it reports per-column type, blanks, distinct values, ranges and top values, and
guesses join keys between files by shared column names with overlapping values.
Read the report before designing anything: blank cells that must not be zero,
ID columns linking files, date spans, and closed vocabularies all show up here.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import struct
from collections import Counter
from pathlib import Path

TABLE = {".csv", ".tsv"}
SHEETS = {".xlsx", ".xls", ".parquet"}  # optional: pandas + openpyxl / pyarrow
JSONS = {".json", ".jsonl", ".ndjson"}
TEXT = {".log", ".txt", ".md"}
IMAGE = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ][\d:.]+(Z|[+-]\d{2}:?\d{2})?)?$")
NUM = re.compile(r"^-?\d+(\.\d+)?$")


def kind(values: list[str]) -> str:
    vals = [v for v in values if v != ""]
    if not vals:
        return "empty"
    for name, pat in (("number", NUM), ("date", DATE)):
        if all(pat.match(v) for v in vals):
            return name
    if all(v.lower() in {"true", "false"} for v in vals):
        return "bool"
    if any("|" in v for v in vals[:200]) and sum("|" in v for v in vals) > len(vals) * 0.2:
        return "pipe-list"
    return "text"


def cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, list):
        return "|".join(cell(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, sort_keys=True)
    return str(v).strip()


def read_tables(path: Path, max_rows: int) -> dict[str, list[dict[str, str]]]:
    """name -> rows. CSV/TSV with the stdlib; each Excel sheet separately and Parquet
    through pandas when installed; JSON/JSONL when the records are objects."""
    ext = path.suffix.lower()
    if ext in TABLE:
        with open(path, encoding="utf-8", newline="") as f:
            return {"": [r for _, r in zip(range(max_rows), csv.DictReader(f, delimiter="\t" if ext == ".tsv" else ","))]}
    if ext in JSONS:
        text = path.read_text(encoding="utf-8", errors="replace")
        recs = json.loads(text) if ext == ".json" else [json.loads(x) for x in text.splitlines() if x.strip()]
        if isinstance(recs, dict):
            recs = list(recs.values()) if all(isinstance(v, dict) for v in recs.values()) else [recs]
        if not recs or not all(isinstance(r, dict) for r in recs):
            return {}
        return {"": [{k: cell(v) for k, v in r.items()} for r in recs[:max_rows]]}
    try:
        import pandas as pd
    except ImportError:
        raise RuntimeError(f"{ext} needs pandas (+ openpyxl for Excel, pyarrow for Parquet): pip install pandas openpyxl pyarrow")
    frames = {"": pd.read_parquet(path)} if ext == ".parquet" else pd.read_excel(path, sheet_name=None, dtype=str)
    return {("" if len(frames) == 1 else str(name)): [{str(k): cell(v) for k, v in r.items()}
            for r in df.head(max_rows).astype(object).where(df.notna(), "").to_dict("records")]
            for name, df in frames.items()}


def profile_xml(path: Path) -> str:
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    tags = Counter(el.tag for el in root.iter())
    lines = [f"root: <{root.tag}>  elements: {sum(tags.values())}", "", "| tag | count |", "|---|---|"]
    return "\n".join(lines + [f"| {t} | {n} |" for t, n in tags.most_common(30)])


def profile_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return f"PDF, {path.stat().st_size // 1024} KB - pip install pypdf to count pages and check for a text layer"
    reader = PdfReader(str(path))
    chars = [len((p.extract_text() or "").strip()) for p in reader.pages]
    kind = "scanned (no text layer): needs OCR/vision" if sum(chars) < 20 * len(chars) else "has a text layer"
    return f"pages: {len(chars)}  text chars: {sum(chars)}  -> {kind}"


def profile_rows(rows: list[dict[str, str]], max_rows: int) -> tuple[str, dict[str, set[str]]]:
    cols = list(dict.fromkeys(k for r in rows for k in r))  # union: JSON records may differ
    out = [f"rows: {len(rows)}{' (truncated)' if len(rows) == max_rows else ''}  columns: {len(cols)}", "",
           "| column | type | blank | distinct | range / top values |", "|---|---|---|---|---|"]
    values: dict[str, set[str]] = {}
    for c in cols:
        vals = [(r.get(c) or "").strip() for r in rows]
        k, filled = kind(vals), [v for v in vals if v]
        values[c] = set(filled)
        if k == "number" and filled:
            nums = [float(v) for v in filled]
            detail = f"{min(nums):g} .. {max(nums):g}"
        elif k == "date" and filled:
            detail = f"{min(filled)[:10]} .. {max(filled)[:10]}"
        else:
            top = Counter(filled).most_common(5)
            detail = ", ".join(f"{v[:30]}×{n}" for v, n in top)
            if len(set(filled)) == len(filled) and filled:
                detail = "all distinct (id?)  e.g. " + filled[0][:30]
        blank = len(vals) - len(filled)
        out.append(f"| {c} | {k} | {blank} ({blank / max(len(vals), 1):.0%}) | {len(set(filled))} | {detail} |")
    return "\n".join(out), values


def profile_json(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix in {".jsonl", ".ndjson"}:
        objs = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        objs = data if isinstance(data, list) else [data]
    keys = Counter(k for o in objs if isinstance(o, dict) for k in o)
    lines = [f"records: {len(objs)}", "", "| key | present in |", "|---|---|"]
    lines += [f"| {k} | {n} |" for k, n in keys.most_common(40)]
    return "\n".join(lines)


def profile_text(path: Path) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    # Mask digits so repeated log templates collapse into one shape.
    shapes = Counter(re.sub(r"\d+", "#", ln)[:120] for ln in lines if ln.strip())
    out = [f"lines: {len(lines)}  distinct shapes: {len(shapes)}", "", "top shapes:"]
    out += [f"- ({n}) `{s}`" for s, n in shapes.most_common(8)]
    return "\n".join(out)


def image_size(path: Path) -> str:
    head = path.read_bytes()[:32]
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", head[16:24])
        return f"{w}x{h}"
    return "?"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset_dir")
    ap.add_argument("--out", default="profile.md")
    ap.add_argument("--max-rows", type=int, default=200_000)
    a = ap.parse_args()
    root = Path(a.dataset_dir)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    report = [f"# Dataset profile: {root}", "", f"{len(files)} files", ""]
    by_ext = Counter(p.suffix.lower() for p in files)
    report += ["| extension | files |", "|---|---|"] + [f"| {e or '(none)'} | {n} |" for e, n in by_ext.most_common()] + [""]
    tables: dict[str, dict[str, set[str]]] = {}
    images = []
    # Folders holding many small text/log files are profiled as one corpus, not file by file.
    by_dir = Counter(p.parent for p in files if p.suffix.lower() in TEXT)
    corpora = {d for d, n in by_dir.items() if n > 5}
    for d in sorted(corpora):
        texts = [p for p in files if p.parent == d and p.suffix.lower() in TEXT]
        lines = [ln for p in texts for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()]
        shapes = Counter(re.sub(r"\d+", "#", ln)[:120] for ln in lines if ln.strip())
        report += [f"## {d.relative_to(root)}/ ({len(texts)} text files, profiled together)", "",
                   f"lines: {len(lines)}  distinct shapes: {len(shapes)}  e.g. {texts[0].name}", "", "top shapes:"]
        report += [f"- ({n}) `{s}`" for s, n in shapes.most_common(10)] + [""]
    for p in files:
        ext, rel = p.suffix.lower(), p.relative_to(root)
        if p.parent in corpora and ext in TEXT:
            continue
        try:
            found = read_tables(p, a.max_rows) if ext in TABLE | SHEETS | JSONS else {}
            if found:
                parts = []
                for sheet, rows in found.items():
                    name = f"{rel}#{sheet}" if sheet else str(rel)
                    md, tables[name] = profile_rows(rows, a.max_rows)
                    parts.append((f"### sheet `{sheet}`\n\n" if sheet else "") + md)
                body = "\n\n".join(parts)
            elif ext == ".xml":
                body = profile_xml(p)
            elif ext == ".pdf":
                body = profile_pdf(p)
            elif ext in JSONS:
                body = profile_json(p)
            elif ext in TEXT:
                body = profile_text(p)
            elif ext in IMAGE:
                images.append(f"- {rel} {image_size(p)} {p.stat().st_size // 1024} KB")
                continue
            else:
                body = f"binary/other, {p.stat().st_size} bytes - inspect manually"
        except Exception as exc:  # report and continue: one bad file must not hide the rest
            body = f"**could not parse: {type(exc).__name__}: {exc}**"
        report += [f"## {rel}", "", body, ""]
    if images:
        report += ["## images", ""] + images + [""]
    # Join-key guesses: same column name in two tables with overlapping values.
    links = []
    names = list(tables)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            for col in set(tables[x]) & set(tables[y]):
                a_vals, b_vals = tables[x][col], tables[y][col]
                if a_vals and b_vals and len(a_vals & b_vals) / min(len(a_vals), len(b_vals)) > 0.5:
                    links.append(f"- `{col}`: {x} <-> {y} ({len(a_vals & b_vals)} shared values)")
    report += ["## Likely join keys", ""] + (links or ["- none found by name; check renamed keys manually"])
    Path(a.out).write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {a.out}: {len(files)} files, {len(tables)} tables, {len(links)} join-key guesses")


if __name__ == "__main__":
    main()
