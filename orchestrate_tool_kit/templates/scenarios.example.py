"""Example scenarios for scripts/coverage.py. Copy and rewrite for the dataset.

One predicate per situation the logic must handle differently: currencies,
blank values needing an image, messages present, pending records, missing
optional inputs, edge statuses. The point is to find scenarios the labelled
rows barely cover.
"""
import csv
from collections import defaultdict
from pathlib import Path


def load_context(dataset_dir: Path):
    """Index side tables by the join key so predicates stay one-liners."""
    def by(name, key):
        out = defaultdict(list)
        path = dataset_dir / name
        if path.exists():
            with open(path, encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    out[r[key]].append(r)
        return out
    return {"events": by("events.csv", "user_id"), "messages": by("messages.csv", "user_id")}


SCENARIOS = {
    "has a message": lambda r, c: bool(c["messages"].get(r["user_id"])),
    "foreign-currency event": lambda r, c: any(e["currency"] != r.get("currency") for e in c["events"].get(r["user_id"], [])),
    "blank amount (needs an image)": lambda r, c: any(not e["amount"] for e in c["events"].get(r["user_id"], [])),
    "pending record": lambda r, c: any(e["status"] == "pending" for e in c["events"].get(r["user_id"], [])),
    "partial allowed": lambda r, c: r.get("allows_partial", "").lower() == "true",
}
