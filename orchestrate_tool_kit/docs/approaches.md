# Approaches that work (and traps that cost points)

For any challenge shaped "data + written spec (+ maybe a few labelled examples) → predictions
graded against hidden answers". Adapt, don't copy. Worked examples come from two real builds
and are marked as such.

## 1. Architecture: deterministic core, model only where judgement on unstructured input is needed

- **Find where the score lives before designing.** Run a cheap ablation: naive deterministic
  logic on the raw data, then the same logic with hand-entered evidence for the labelled rows
  (values read off documents, facts from messages applied). If evidence moves the error a lot,
  the model belongs at the evidence boundary only.
- **Everything numeric, every label, every output string is code** unless the task is genuinely
  generative. The model turns untrusted text/images into typed facts (closed enums, nullable fields,
  quoted evidence) and nothing else.
- **One decision object per row produces every output field.** Fields computed in separate places
  drift into contradictions that an invariant would have caught.

## 2. Initial data extraction by modality

| Data | Approach |
|---|---|
| CSV / TSV / Excel / Parquet | Load once in one module; convert dates, numbers, booleans, list-in-a-cell there. A blank stays missing, never 0. Profile every sheet. |
| JSON / JSONL | Flatten records at the boundary; keep the raw id. Key presence counts reveal scenarios (optional keys). |
| Logs / free text corpora | Mask digits/ids to collapse lines into templates (`profile_data.py` does this per folder); regex the templates; send only the remainder to a model. |
| Messages / emails / notes | Model extraction into a closed intent enum with a "not enough information" option; batch independent short items; keep a regex fallback per intent so an outage degrades per item. |
| Images / scanned PDFs | Vision model reads one value per document with the linked record as context; quote the line read; flag cropped totals as partial; cross-check magnitude and currency in code; hand-verify when there are only a few dozen. |
| Text PDFs | Extract the text layer (`pypdf`) and treat as text; only send to vision if the layer is empty. |
| XML / config | Parse with ElementTree; treat as reference data with exact lookups. |
| Reference tables (rates, limits, codes) | Exact-match lookups that raise on a miss; record the date semantics; block look-ahead to data after the as-of date. |

Cache every model output keyed by prompt + schema + model + attachment bytes (`llm_cache.py`); the final
run is then offline, free and reproducible. Providers, batch and prompt caching: `docs/llm_providers.md`.

## 3. Turning the spec and labels into logic

- **Rule register first** (`templates/rule_register.md`): every rule is SPEC, SAMPLE, CONVENTION or
  UNTESTED. Spec-vs-label conflicts: `reconciling-spec-and-sample-labels` skill.
- **Back-solve labels into component targets.** If an output is a known function of an internal
  quantity, invert each label to get a direct target for that component and debug it alone.
  *(Worked example: `safe_amount = lowest projected balance − minimum` turned 21 labels into 21
  forecast targets.)*
- **Oracle test.** Feed the true component value into the unchanged downstream logic; whatever is
  still wrong is a logic fault, the rest belongs to the component.
- **Check the noise floor before tuning.** Compare the precision a field needs with the noise in its
  inputs. *(Worked example: labels were whole numbers while history carried ~7% noise; the needed
  0.25% precision was unreachable, so tuning would only have overfit.)*

## 4. Evaluation, by how many labels you have

| Labels | Primary signal | Tools |
|---|---|---|
| Some (5-50) | per-column score vs a pinned run; invariants and diffs on every scored row; coverage of scenarios | `score.py`, `check_invariants.py`, `compare.py`, `coverage.py` |
| None | invariants from the spec; diff every change and hand-check a stratified sample; hand-label 20-30 rows yourself across scenarios and score against those | same, with your own labels |
| Free text is scored | objective checks first (facts cited exist in the decision object), then a calibrated judge | `prompts/judge_rubric.md` |

Report numeric tolerance against the truth. "Within 5% of the requested amount" flatters: a prediction
of 0 against a truth of 737 passes when 737 is under 5% of the request.

A blind second opinion (fresh agents given only inputs + spec) is only worth trusting where it beats
the system on the labelled rows; use its disagreements as a review list, never as labels.
*(Worked example: blind agents scored below the system on every field; where both agreed they were
right 20/20.)*

## 5. Other challenge shapes

- **RAG / question answering over documents**: chunk by document structure, keep source ids on every
  chunk, retrieve with a cheap lexical + embedding mix, answer with citations, and validate in code that
  every cited id exists and the quoted span is in it. Score retrieval (did the right chunk come back)
  separately from answer quality.
- **Classification of free text**: closed label set with one-line definitions and the boundary against
  the nearest label; "not enough information" as a label; macro-F1, not accuracy; confusion matrix to
  find the label pair the model mixes up.
- **Generation-graded tasks**: template what can be templated, generate only the rest, and check every
  number/date in the text against the decision object before submission.
- **Agent / tool-use tasks**: smallest tool set, `max_steps` and a cost cap, every tool result treated as
  data; see the `agentic-pipeline-design` skill.

## 6. Traps that cost real points

- Scoring a stale predictions file: regenerate before every score.
- Shipping a stale package/README: rebuild package, README numbers and usage report from the final run,
  then unpack fresh and reproduce the output byte for byte.
- Deleting a sample-backed rule as "overfit", or stretching it to other fields.
- Comparing values in different units inside an invariant or a check (currency, timezone, per-month vs total).
- Calendar arithmetic by fixed day counts when the domain steps by calendar month.
  *(Worked example: anchoring a monthly payday 30 days back landed it on the 16th instead of the 15th and
  flipped 10 deadline decisions.)*
- `cmd | tail -1 && git commit`: the commit checks `tail`'s exit code. Use `set -o pipefail` or run unpiped.
- Hand-typed or estimated timestamps in a graded transcript: use `scripts/log_entry.py`.
- Grid-searching parameters on ~20 labels: fix structure first; tune only spec-open constants, leave-one-out.
