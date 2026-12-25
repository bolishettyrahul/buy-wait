"""Per-message coverage table for the extraction layer -> evaluation/extraction_coverage.csv

For each of the 215 messages: what the extractor must produce (intent + slots),
which template it is, how many labelled-sample messages share that intent and
template, and how many independent extractions agree with the shipped one.

Agreement across models is a reliability signal that does not depend on the 25
labelled samples, which is the point: a slice that the samples never exercise but
that every model reads identically is safer than one the samples cover once.

    python code/evaluation/extraction_coverage.py
"""
from __future__ import annotations

import collections
import json
import pathlib
import re
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import io_layer  # noqa: E402
from extract import cache as EC  # noqa: E402
from extract.contract import NO_NEW_CASHFLOW  # noqa: E402
from extract.run_extract import _ungrounded  # noqa: E402

OUT = HERE / "extraction_coverage.csv"
COMPARE = EC.CACHE_DIR / "model_compare"
SLOTS = ("amount", "currency", "effective_date", "secondary_amount", "percent_change")
INDONESIAN = re.compile(r"\b(Anda|telah|yang|Gaji|dari|untuk|sudah|belum|Halo|Berikut)\b")


def template(text: str) -> str:
    """Message with the variable parts masked: greeting/intro sentence, trailing
    reference, currency codes, dates and numbers."""
    sents = re.split(r"(?<=[.!?])\s+", " ".join(str(text).split()))
    core = " ".join(sents[1:-1] if len(sents) > 2 else sents)
    core = re.sub(r"\b(IDR|USD|EUR|INR|ZAR)\b", "<CUR>", core)
    core = re.sub(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2} [A-Z][a-z]+ \d{4}\b", "<DATE>", core)
    return re.sub(r"\d[\d,.]*", "<N>", core)


def ledger(path: pathlib.Path) -> dict[str, dict]:
    """Model-produced message records only: a regex stub fallback is not a vote."""
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return {r["source_id"]: r for r in rows if r.get("kind") == "message"
            and r.get("raw", {}).get("extractor") != "stub_fallback"}


def main() -> None:
    data = io_layer.load()
    msgs = data.messages.set_index("message_id")
    sample_ids = set(data.samples.request_id)
    base = ledger(EC.LEDGER_FILE)
    others = {p.stem: led for p in sorted(COMPARE.rglob("*.jsonl")) if (led := ledger(p))}

    msgs["template"] = msgs.message_text.map(template)
    tid = {t: f"T{i:02d}" for i, t in enumerate(msgs.template.value_counts().index, 1)}
    msgs["split"] = ["sample" if r in sample_ids else "eval" for r in msgs.request_id]
    msgs["intent"] = [base[m]["intent"] for m in msgs.index]
    in_samples = msgs[msgs.split == "sample"]
    s_intent = collections.Counter(in_samples.intent)
    s_template = collections.Counter(in_samples.template)

    rows = []
    for mid, m in msgs.iterrows():
        b = base[mid]
        agree = {f: sum(1 for o in others.values() if mid in o and o[mid].get(f) == b.get(f))
                 for f in ("intent", "amount", "effective_date")}
        n = sum(1 for o in others.values() if mid in o)
        unseen_intent = s_intent[b["intent"]] == 0
        disagree = n and min(agree.values()) < n
        risk = ("HIGH" if unseen_intent or disagree else
                "MEDIUM" if s_template[m.template] == 0 else "LOW")
        rows.append({
            "message_id": mid, "request_id": m.request_id, "split": m.split,
            "language": "id" if INDONESIAN.search(m.message_text) else "en",
            "intent": b["intent"],
            "moves_cash": b["intent"] not in NO_NEW_CASHFLOW,
            **{s: b.get(s) for s in SLOTS},
            "slots_tested": "+".join(s for s in SLOTS if b.get(s) is not None) or "intent only",
            "template_id": tid[m.template], "template_size": int((msgs.template == m.template).sum()),
            "sample_msgs_same_intent": s_intent[b["intent"]],
            "sample_msgs_same_template": s_template[m.template],
            "models_agree_intent": f"{agree['intent']}/{n}",
            "models_agree_amount": f"{agree['amount']}/{n}",
            "models_agree_date": f"{agree['effective_date']}/{n}",
            "grounded": not _ungrounded(b, m.message_text),
            "risk": risk,
            "text": " ".join(m.message_text.split()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8")

    print(f"wrote {len(df)} rows -> {OUT}\n  agreement from {len(others)} other extractions: {', '.join(others)}\n")
    g = df.groupby("intent").agg(
        msgs=("message_id", "size"), eval=("split", lambda s: (s == "eval").sum()),
        samples=("split", lambda s: (s == "sample").sum()), templates=("template_id", "nunique"),
        templates_unseen=("sample_msgs_same_template", lambda s: int((s == 0).sum())),
        indonesian=("language", lambda s: (s == "id").sum()), moves_cash=("moves_cash", "first"),
        slots=("slots_tested", lambda s: s.mode().iat[0]),
        high=("risk", lambda s: (s == "HIGH").sum()), medium=("risk", lambda s: (s == "MEDIUM").sum()))
    pd.set_option("display.width", 250)
    print(g.sort_values(["moves_cash", "eval"], ascending=[False, False]).to_string())
    print("\nrisk:", df.risk.value_counts().to_dict(), "  grounded:", int(df.grounded.sum()), "/", len(df))


if __name__ == "__main__":
    main()
