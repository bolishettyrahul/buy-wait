"""Append a transcript/log entry stamped from the real clock, never a typed guess.

    python scripts/log_entry.py --log log.txt --title "Fix pending-duplicate check" \
        --prompt prompt.txt --summary "..." --action "edited audit.py" --action "ran tests" \
        [--failure] [--tool "Claude Code"]

--failure appends a FAILURES-style entry instead: pass --behaviour, --cause,
--fix and --effect. The entry is numbered after the last F-### in the file.
Adjust the per-turn layout to whatever the challenge's logging rules require.
"""
from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--tool", default="Claude Code")
    ap.add_argument("--prompt", default="", help="file holding the verbatim user prompt")
    ap.add_argument("--summary", default="")
    ap.add_argument("--action", action="append", default=[])
    ap.add_argument("--failure", action="store_true")
    ap.add_argument("--behaviour", default="")
    ap.add_argument("--cause", default="")
    ap.add_argument("--fix", default="")
    ap.add_argument("--effect", default="")
    a = ap.parse_args()
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    log = Path(a.log)
    existing = log.read_text(encoding="utf-8") if log.exists() else ""

    if a.failure:
        n = max([int(x) for x in re.findall(r"^## F-(\d+)", existing, re.M)] or [0]) + 1
        entry = (f"## F-{n:03d} — {a.title} ({stamp})\n\n"
                 f"- Incorrect behaviour: {a.behaviour}\n- Root cause: {a.cause}\n"
                 f"- Fix: {a.fix}\n- Measured effect: {a.effect or 'NOT MEASURED YET'}\n")
    else:
        prompt = Path(a.prompt).read_text(encoding="utf-8").strip() if a.prompt else "(not recorded)"
        actions = "\n".join(f"* {x}" for x in a.action) or "* (none)"
        entry = (f"## [{stamp}] {a.title[:80]}\n\nUser Prompt (verbatim, secrets redacted):\n{prompt}\n\n"
                 f"Agent Response Summary:\n{a.summary}\n\nActions:\n{actions}\n\nContext:\ntool={a.tool}\n")
    sep = "" if not existing or existing.endswith("\n\n") else ("\n" if existing.endswith("\n") else "\n\n")
    with open(log, "a", encoding="utf-8") as f:
        f.write(sep + entry)
    print(f"appended to {log} at {stamp}")


if __name__ == "__main__":
    main()
