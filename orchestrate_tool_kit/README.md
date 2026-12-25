# orchestrate_tool_kit

Reusable tools and a playbook for graded dataset challenges: a written problem
statement, a folder of data (CSV, JSON, logs, images, PDFs…), a handful of solved
examples, and N rows to predict, scored per column against hidden answers. Often
also graded: the code package and the chat transcript.

Copy this folder into the new challenge repo (e.g. as `toolkit/`). Scripts need
Python 3.10+ and the standard library; optional extras unlock more:
`pip install pandas openpyxl pyarrow pypdf` (Excel, Parquet, PDFs) and
`pip install groq google-genai openai anthropic` (LLM providers, batch).

Inputs the scripts read: CSV, TSV, JSON, JSONL, Excel (every sheet), Parquet, XML,
logs/text (folders of many files are profiled as one corpus), PDFs, images.

## Playbook

| Phase | Goal | Do | Tools |
|---|---|---|---|
| 0 Recon (first hour) | Know the data and the rules before designing | Read the statement twice. Profile every file. List the output columns, their allowed values and every sentence that links two columns. Count scenarios in labelled vs scored rows. | `profile_data.py`, `coverage.py` |
| 1 Contract | Decide what each rule is and where it came from | Fill the rule register (SPEC / SAMPLE / CONVENTION / UNTESTED). Turn linking sentences into invariants. Write the score config. | `templates/rule_register.md`, `templates/invariants.example.py`, `templates/score_config.example.json` |
| 2 Baseline | A valid, submittable output early | Naive deterministic pipeline -> passes invariants -> score it -> `--set-pin`. Keep it as the fallback submission. | `check_invariants.py`, `score.py` |
| 3 Evidence layer | Make the inputs true | Model only where text/images must become facts: closed schema, fenced untrusted data, not-enough-info path, cached, budgeted. | `prompts/`, `llm_cache.py` |
| 4 Improve | Raise the hidden score, not just the sample score | One change at a time. Each change: score vs pin (no column may drop) + compare on all scored rows + invariants. Hand-check rows that move toward the favourable outcome. | `score.py`, `compare.py`, `check_invariants.py` |
| 5 Ship | Reproducible, honest package | Regenerate everything from the final code; rebuild README numbers and usage report from that run; unpack the package fresh and reproduce the output byte for byte. | — |

Throughout: append a log entry per turn and a numbered failure entry per bug, with
clock timestamps.  `python scripts/log_entry.py --help`

## Scripts

| Script | Use |
|---|---|
| `profile_data.py <dir>` | One markdown report over every file: per-table/sheet column types, blanks, ranges, closed vocabularies, join keys across formats, log templates, PDF text layer vs scanned, image sizes |
| `coverage.py --scenarios s.py --labelled l --scored r [--key id]` | Scenario counts labelled vs scored; flags scenarios the labels barely test. `--key` when the label file holds answers only |
| `score.py --truth --pred --config [--set-pin]` | Per-column metrics: accuracy, macro-F1, miss directions, MAE/RMSE/MAPE, set micro-F1; exit 2 on any regression vs the pin |
| `check_invariants.py --rules r.py --pred out --inputs in --key id` | Label-free rules over every row; exit 1 on any violation |
| `compare.py old new --key id --order-column c --order a,b,c` | What a change did to every row; flags moves to more favourable outcomes |
| `providers.py` | Groq / Gemini / Bedrock adapters, model ladder for quota errors, `--list` available models |
| `claude_provider.py` | Claude adapter (structured JSON, images/PDFs, system-prompt caching, refusal fallbacks, exact cost incl. cache pricing) + Message Batches |
| `llm_cache.py` | Content-addressed cache (incl. image/PDF bytes), offline mode, pre-call budget, validate + one retry with feedback, call log for the cost report |
| `batch.py` | Groq, Gemini and Claude batch APIs (~50% cheaper); results land in the same cache |
| `log_entry.py` | Transcript entries and numbered failure entries stamped from the real clock |
| `tk_io.py` | Shared reader (CSV/JSON/JSONL/Excel/Parquet) used by the scripts above |

A verification chain that cannot commit on red:

```bash
set -o pipefail
python pipeline.py && python toolkit/scripts/check_invariants.py ... && python toolkit/scripts/score.py ... && git commit -m "..."
```

## Prompts

`prompts/extractor_system.md` (evidence extractor system prompt),
`prompts/task_templates.md` (message, document, batch and closed-label classification
user turns), `prompts/record_schema.example.json` (strict output schema),
`prompts/judge_rubric.md` (only for subjective free-text fields, with calibration).

## Models

Default: **Groq** (`openai/gpt-oss-120b`, or `-20b` for volume) for text extraction,
**Gemini Flash** for images and scanned PDFs, **Claude** (`claude-opus-5-5`) for hard or
ambiguous items and as a second opinion, **Bedrock** only as a fallback. Measure on
the labelled rows before committing; freeze one model per job for the final run.
Details, batch and caching: `docs/llm_providers.md`.

## Read next

`docs/approaches.md`: per-modality extraction, decision-logic patterns, evaluation
with and without labels, other challenge shapes (RAG/QA, classification, generation,
agents), and the traps that cost points. `docs/llm_providers.md`: providers, batch
APIs, the three caching layers, cost reporting.
