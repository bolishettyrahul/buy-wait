# LLM providers: Groq first, Gemini for documents, Claude for hard cases, Bedrock if needed

Facts below were checked against provider docs on 2026-10-24; model ids, prices and
limits change, so re-check with `python scripts/providers.py --list <provider>` and the
docs before a challenge. Lessons marked *(measured)* come from real runs.

## Default choice

| Job | Provider / model | Why |
|---|---|---|
| Text → structured facts (messages, notes, logs, emails) | **Groq** `openai/gpt-oss-120b`; `openai/gpt-oss-20b` when volume or the daily token cap matters | In head-to-head runs Groq matched or beat the alternatives on extraction *(measured)*; very fast; strict JSON schema works on gpt-oss *(measured)* |
| Images, scanned PDFs, receipts | **Gemini** Flash (`gemini-3.8-flash` per the docs; keep a lite model as the next ladder rung) | Native image/PDF input. Groq has no production vision model |
| Hard or ambiguous items; second opinion; images/PDFs too | **Claude** `claude-opus-5-5` (Anthropic API, `scripts/claude_provider.py`) | Strongest reasoning of the set; native image + PDF input; schema-guaranteed JSON; refusal fallbacks. Costs more per token than Groq, so measure whether it earns that on your labelled rows |
| Fallback | **Amazon Bedrock** (OpenAI-compatible endpoint, API key as bearer token) | Only if the others are blocked or a Bedrock model wins a measured comparison |

Always pick by measurement, not reputation: run 2-3 candidates through the same prompt and
validator on the labelled rows (and a slice of unlabelled ones), compare field accuracy,
schema-failure rate, cost and latency, then freeze one model per job for the final run.

## Provider lessons

**Groq**
- Production models: `openai/gpt-oss-120b` ($0.15 / $0.60 per 1M in/out), `openai/gpt-oss-20b`
  ($0.075 / $0.30), `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`. Developer plan: 250K TPM / 1K RPM
  for gpt-oss. Free/dev tiers also cap tokens per DAY *(measured: a 200K/day cap stopped a run mid-way)*.
- `response_format={"type": "json_schema", "json_schema": {..., "strict": True}}` works on gpt-oss *(measured)*.
  Very complex schemas (large enums + nullable unions + regex) can be rejected as "too complex":
  simplify the schema and validate in code.
- Batch several short independent items per call (10 messages/call worked *(measured)*); validate that
  every id comes back exactly once.

**Gemini**
- Free-tier quotas are per model per project per day; a 429 `RESOURCE_EXHAUSTED` names the limit
  *(measured: 20 requests/day on a Flash model)*. Use `providers.Ladder` to step to the next model.
- Thinking tokens are billed as output: count `thoughts_token_count` in cost reports.
- The tested path asks for `response_mime_type="application/json"` with the schema stated in the prompt,
  then validates in code.

**Claude (Anthropic API)** — checked against Anthropic's API docs on 2026-10-24
- Models: `claude-opus-5-5` ($4 / $20 per 1M, cache reads $0.20; the default), `claude-sonnet-5-5`
  ($2 / $10, cache reads $0.20), `claude-haiku-5-5` ($0.10 / $0.50 up to 100K-token prompts). 1M context.
  List live with the Models API. Which one is a measured choice, not a default to drop to for cost.
- Credentials: `ANTHROPIC_API_KEY`, or `ant auth login` (the SDK picks the profile up with no env var).
- Structured JSON: `output_config={"format": {"type": "json_schema", "schema": ...}}`; schema needs
  `additionalProperties: false` and every key in `required`. Check `stop_reason` first: `"refusal"`
  (with `stop_details.category`) and `"max_tokens"` mean there is no usable JSON.
- Thinking is always on for Opus 5.5 and counts toward `max_tokens` (adapter uses 16,000); depth is set by
  `output_config.effort` (`low`…`max`, default `medium` on Opus 5.5). Sampling parameters such as
  `temperature` are rejected (400) on every model, so reproducibility comes from the local cache.
- Live calls opt into server-side refusal fallbacks: beta `server-side-fallback-2026-07-01` + `fallbacks: "default"`
  (sent through `extra_body` because SDK 0.91 typings predate it). The Batches API rejects `fallbacks`.
- The adapter's env vars are `TOOLKIT_CLAUDE_EFFORT`, `TOOLKIT_CLAUDE_CACHE_TTL`, `TOOLKIT_CLAUDE_MAX_TOKENS` —
  prefixed because a plain `CLAUDE_EFFORT` may already be set by Claude Code in the same shell *(measured)*.

**Bedrock (OpenAI-compatible endpoint)**
- Many listed models are access-denied for a given account: probe with one tiny call before planning.
- Calls can hang for minutes: 120 s timeout, `max_retries=0`, own retry loop *(measured)*.
- Constrained decoding corrupted decimals in `number` fields (1346.40 came back as 134640) *(measured)*:
  `providers.numbers_as_strings(schema)` requests strings; parse them in the validator.

## Caching: three layers, use all of them

| Layer | What | How |
|---|---|---|
| 1. Local response cache | Never pay twice for the same prompt; final run offline and reproducible | `llm_cache.Runner` keys on model + system + user + schema + attachment bytes; `offline=True` for the final run |
| 2. Provider prompt-prefix cache | Cheaper/faster repeated prefixes | **Groq**: automatic on gpt-oss models, 50% off cached input tokens, 128-1024 token minimum prefix, expires after 2 h unused, reported in `usage.prompt_tokens_details.cached_tokens`. **Gemini**: implicit caching automatic on 2.5+ (min 4,096 tokens on 3.x Flash, 2,048 on 2.5); explicit caches via `client.caches.create(..., ttl=...)` (default 1 h), referenced with `cached_content=cache.name`. **Claude**: explicit — a `cache_control: {"type": "ephemeral"}` marker on the last block of the shared prefix (the adapter puts it on the system prompt); min 512 tokens on the 5.5 models, else it silently doesn't cache; TTL 5 min (refreshed on every read) or `"ttl": "1h"`; writes 1.25x input (2x for 1 h), reads 0.05x on Opus 5.5 / 0.1x elsewhere; check `usage.cache_read_input_tokens` > 0 on the second identical-prefix call. Avoid top-level automatic caching when each prompt ends in unique item text: it writes a new entry per item that is never read |
| 3. Batch results into the same cache | 50% cheaper bulk runs | `batch.py collect` writes into the Runner's cache |

To get prefix-cache hits, order every prompt **static → variable**: system rules, schema, few-shot
examples first and byte-identical across calls; the item (message, record, timestamp) last. Never put
a timestamp or request id at the top of the prompt.

## Batch APIs: when and how

Use batch for the bulk extraction once prompts and validators are frozen (after a live dry run on
~20 items). Not for iteration: turnaround is minutes to hours.

| | Groq | Gemini | Claude (Message Batches) |
|---|---|---|---|
| Discount | 50%, and batch usage does not count against normal rate limits | 50% | 50% on all tokens |
| Input | JSONL: `custom_id`, `method: POST`, `url: /v1/chat/completions`, `body` (≤ 50,000 lines, 200 MB) | JSONL: `key`, `request` (a GenerateContentRequest), uploaded with `mime_type="jsonl"` (≤ 2 GB); inline list for < 20 MB | `client.messages.batches.create(requests=[Request(custom_id, params)])`, ≤ 100,000 requests / 256 MB; `custom_id` ≤ 64 chars |
| Window | `completion_window` "24h" to "7d" | target 24 h, expires after 48 h | most within 1 h, max 24 h; results kept 29 days |
| Results | output file + error file, any order: match on `custom_id` | results file (JSONL) or inline responses: match on `key` | `batches.results(id)` stream, any order: match on `custom_id`; types succeeded / errored / canceled / expired |
| Models | gpt-oss-20b/120b, llama 3.x, whisper | generateContent models, one model per job | any; vision, PDFs, structured outputs and prompt caching all work in batches (no refusal `fallbacks`) |

Bedrock batch inference also exists (S3 input/output, IAM role, JSONL of `recordId` + `modelInput`);
its discount was not verified against AWS pricing here, so check before relying on it.

Workflow: `batch.py <provider> submit requests.jsonl --state state.json` → keep `state.json` (job id)
→ `batch.py <provider> status` → `batch.py <provider> collect --cache-dir cache/llm --log cache/llm_calls.jsonl
--price-in <batch rate> --price-out <batch rate>` → run the pipeline normally: cached items replay, failures
are called live with retry-with-feedback. Batch creation is not idempotent: check status before resubmitting.

## Cost report

Every live and batch call is one line in `cache/llm_calls.jsonl` (mode, model, in/out/cached tokens,
USD, latency). Generate the usage report from that file for the FINAL run only, per model and total,
with tokens per item and cost per item.
