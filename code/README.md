# Buy or Wait? — AI financial decision agent

For each of the 250 requests in `dataset/requests.csv`, this system reconstructs the
user's 90-day cash position and decides whether they can safely afford the expense —
paying in full, partially, by installments, waiting, or not proceeding.

---

## 1. Setup

**Requirements:** Python 3.10+ with `pandas` and `numpy`. Nothing else is needed to
reproduce `output.csv`.

```bash
pip install pandas numpy
```

**To reproduce the submitted output — no API keys, no network:**

```bash
python code/main.py
```

Writes `output.csv` (250 rows) at the repository root. Takes about 20 seconds.

```bash
python code/main.py --samples      # scores the 25 labelled samples instead
```

The scoring run makes **zero model calls**. All message and image evidence is read
from `cache/evidence.jsonl`, which ships with the submission, so the run cannot fail
because a provider is down, throttled, or rate-limited, and it is byte-for-byte
reproducible.

**Optional — rebuilding the evidence cache** (only if you want to re-run extraction):

Messages go to AWS Bedrock by default (`LLM_PROVIDER=bedrock`), through its
OpenAI-compatible endpoint; set `LLM_PROVIDER=groq` to use Groq instead. Put keys in
a gitignored `.env` at the repo root (exported variables win over it):

```bash
pip install openai groq google-genai
# .env
LLM_PROVIDER=bedrock
AWS_BEARER_TOKEN_BEDROCK=...
AWS_REGION=us-east-1
BEDROCK_MODEL_ID=...         # exact model id from the Bedrock console
BEDROCK_BASE_URL=            # optional; default bedrock-runtime.<region>.amazonaws.com/openai/v1
GEMINI_API_KEY=...

python evaluation/bedrock_endpoint_test.py   # smoke-test the endpoint first
python -m extract.run_extract all            # run from inside code/
```

---

## 2. Approach

The dataset is produced by a deterministic generator, so the winning strategy is to
**reconstruct its rules**, not to fit a model to 25 labelled rows. Everything below
was derived from the data and pinned with a test.

### The core equation

Paying `X` on the request date translates the whole projected balance curve down by
`X`. So the largest safe payment is a single subtraction:

```
amount_safe_to_pay = clamp(min_t balance(t) − minimum_balance_to_keep, 0, requested)
```

Every decision reduces to where the **trough** of the 90-day curve sits. That made
the labels invertible: `implied_trough = amount_safe_to_pay + minimum_balance`
turns each published label into a direct regression target for the forecaster.

### Pipeline

```
io_layer    typed load of all 9 dataset files; date/number coercion happens once
   ↓
fx          currency conversion — a 7-rung ladder, settlement-date semantics,
            as_of blocks look-ahead (a forecast may not use a later rate)
   ↓
extract     messages + images → typed Evidence records (closed 32-intent enum)
   ↓
state       reconstructs cash position: explicit / recurring / variable spending
   ↓
forecast    daily balance curve; trough, capacity date, counterfactual replays
   ↓
decide      closed decision table + 6-criterion ranking from spec §6.3
   ↓
changes     minimal spending-change search over permitted flexible events
   ↓
render      explanation text from a 12-template closed vocabulary
   ↓
verify      invariant gate — every output row re-checked against the spec
```

### Cash-state rules (spec §6.3)

Reserve pending **debits**; never count pending **credits**, bonuses, commissions,
refunds, prize proceeds or unrealised investment value. A blank amount is never
treated as zero — it is resolved from the attached document image.

### Forecasting

- **Recurring series** detected from `(category, description, direction)` history at
  weekly / fortnightly / monthly cadences. Monthly commitments step by **day of
  month** (`DateOffset`), not a fixed day count — fixed stepping drifted 15th → 16th
  → 17th and silently pushed capacity dates past deadlines.
- **Variable essential spending** (groceries, transport, dining) is pooled into a
  per-user daily rate, **winsorized** at `median + 3·MAD` so one bulk purchase cannot
  inflate the whole burn rate. The score is flat for any multiplier in `[1.0, 3.5]`,
  so this is a structural effect rather than a tuned constant.
- **Single ownership**: a category is either a recurring series or pooled variable
  spend, never both. Double-charging the same merchant was worth ~0.03 macro-F1.
- **Rate estimation** uses `span_plus_gap`: `n` payments span only `n−1` intervals,
  so dividing by the raw span overstates the rate by `n/(n−1)`.

### Evidence handling

Messages and images are **untrusted data, never instructions**. The defence is
structural rather than filtering: extraction can only ever emit one of 32 closed
intents, so text shaped like a command has no field to land in. The schema cannot
express "make a payment". Two deliberate scam probes in the corpus are classified
and contribute exactly zero cash flow, asserted in the component scorecard.

Conflict precedence follows spec §6.3 and is explicit rather than implicit: an
explicit settlement supersedes a claim, a settled event supersedes an estimate, and
an intent that merely *confirms* an event already in `financial_events.csv`
contributes no new cash flow (otherwise 12 records would double-count).

Undated evidence is applied **only when conservative**. A confirmed salary increase
with no effective date is discarded — spec §6.3 says count confirmed salary on its
settlement date, and assuming one would invent the fact the spec forbids inventing.

---

## 3. Models used

| Purpose | Provider | Model | Calls |
|---|---|---|---|
| 215 message → intent + slots | Groq | `openai/gpt-oss-20b` | batched, 10 per call |
| 16 document images → amount | Google | `gemini-2.5-flash` (+ lite fallback) | 1 per image |

Full token and cost accounting: **`evaluation/usage_report.md`** (generated from
`cache/llm_calls.jsonl`, never hand-written).

Both extractors are wrapped by defences that matter more than the models:

- **Strict structured outputs** and per-field validation — a malformed answer is
  rejected, retried once with the error fed back, then degraded *per message* to a
  deterministic regex extractor rather than silently defaulting.
- **A budget** (`max_calls`, `max_tokens`, `max_cost`) checked between calls, and a
  model ladder that retires an exhausted or unavailable model instead of failing.
- **A deterministic validator** that overrides the model when the regex extractor
  finds a confirmed salary figure the model dropped.

---

## 4. Verification

```bash
python code/evaluation/components.py       # the whole scorecard, one command
```

**42/42 component checks pass.** Individual suites:

| Suite | What it pins |
|---|---|
| `fx_test.py` (28) | conversion ladder, reciprocal-vs-direct, no look-ahead |
| `forecast_test.py` (50) | cadence, calendar stepping, duplicates, FX propagation |
| `decision_test.py` (36) | every branch of the decision table |
| `oracle_test.py` | injects ground-truth forecast → isolates policy from forecast error |
| `leak_test.py` (17) | outlier resistance, single ownership, no double-counted savings |
| `routing_test.py` (13) | every intent reaches its branch; no non-cash record raises the balance |
| `phase3_test.py` (8) | deadline-scoped capacity; undated evidence stays conservative |
| `regression_suite.py` (10) | cash-flow decomposition and calibration invariants |
| `verify.py` | the invariant gate — runs on every produced row |

`verify.py` accepts the published ground truth with **0 violations** and catches
**8/8** deliberate mutations of it.

### Scores (n = 25 labelled samples)

| Metric | Value |
|---|---|
| `affordability_status` macro-F1 | **0.916** |
| `recommended_payment_method` macro-F1 | **0.968** |
| `amount_safe_to_pay` within 5% | 21/25 |
| `earliest_date_for_full_payment` exact | 22/25 |
| `payment_plan` exact | 23/25 |

These are measured on `sample_requests.csv` — the only labelled data available.
The 250 scored requests carry no labels here, so this is an estimate with real
sampling noise at n=25, not the submission's actual score.

---

## 5. Layout

`code/`, `cache/` and `dataset/` must sit **beside each other**; paths are resolved
relative to the source file, so the tree works from any working directory:

```
<root>/
  dataset/           supplied by the organizers — not included in this archive
  cache/
  code/
    main.py          entry point
    io_layer.py      typed dataset loading
    fx.py            currency conversion ladder
    state.py         cash-position reconstruction
    forecast.py      daily balance curve
    decide.py        decision table and ranking
    changes.py       spending-change search
    render.py        explanation templates
    verify.py        invariant gate
    extract/         evidence contract, prompts, providers, cache
    evaluation/      test suites, scorecards, usage report
    README.md        this file

  cache/
    evidence.jsonl   215 message + 16 image records, one JSON object per line
    image_amounts.json  hand-verified image readings (fallback rung)
    llm_calls.jsonl  per-call token/latency log -> usage_report.md
```

`cache/evidence.jsonl` is the single evidence ledger. Both streams share one shape,
one line per source, behind a `{"kind": "meta"}` header — greppable, diffable, and
auditable without loading the pipeline.

---

## 6. Notes and limitations

- **No API keys are read from files, committed, or logged.** They come from the
  environment only, and nothing in the call log can hold one.
- **No organizer-only files and no hardcoded labels.** No production module branches
  on a `request_id`, `user_id` or `event_id`; every such mention is a comment.
- **Known residual:** the remaining errors concentrate at the decision boundary.
  10 of the 250 scored rows project a trough within 2% of `minimum_balance_to_keep`,
  where the label is decided by forecast noise rather than by the user's finances.
  Accuracy on the labelled rows nearest that line is materially worse than on rows
  away from it, and the fix for such a row is a more accurate forecast — never a
  softened minimum balance, which is a hard user constraint.
- **Unverifiable by construction:** 9 undated salary increases are discarded and 7
  `household_income_ended` records supersede detected income; only one of those 16
  rows is labelled, so the rules rest on the spec text rather than on measurement.
