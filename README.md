# Ecocoding: MindShift 3.0 backend

An adaptive LLM optimisation backend that **reduces unnecessary tokens and picks the least resource-hungry model that is still good enough**, with every estimate traced back to `master_environmental_dataset.csv`.

Built for the MindShift 3.0 Data Science & AI Hackathon (GDSC ENET'Com, "Towards sustainable intelligence").

**Central principle:** minimise resource consumption while keeping the answer quality users need.

```
                       USER INPUT
                 +----------+----------+
                 v                     v
            Raw Prompt            Uploaded File
                 v                     v
         PROMPT REORGANIZER     DOCUMENT CONVERTER
                 v                     v
         Structured Markdown    Clean Markdown
                 +----------+----------+
                            v
                     CONTEXT MANAGER   (pinned instructions, summary, relevant excerpts, budget)
                            v
                       LLM ROUTER      (task analysis -> dataset scoring -> model choice)
                  +---------+---------+
                Small     Medium    Powerful
                  +---------+---------+
                            v
                    QUALITY EVALUATION -> accept, or escalate to a stronger model
                            v
              MONITORING (tokens, energy, carbon, water vs baseline)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                       # optional: add a HELPER_MODEL / API keys
cp /path/to/master_environmental_dataset.csv backend/data/
uvicorn backend.main:app --reload          # run from the repository root
```

Open **http://localhost:8000/** for the **Tally** frontend, which the backend serves from `frontend/index.html`. Open **http://localhost:8000/docs** for the Swagger UI.

### Running real models (example: Groq)
Add these lines to `.env` (`HELPER_MODEL` is optional and makes prompt extraction and summaries use the LLM):
```
GROQ_API_KEY=gsk_...
ENABLE_EXECUTION=true
ROUTER_MODEL_MAP={"meta.llama3-1-8b-instruct-v1:0": "groq/llama-3.1-8b-instant", "us.meta.llama3-3-70b-instruct-v1:0": "groq/llama-3.3-70b-versatile"}
ROUTER_FALLBACK_MODEL=groq/openai/gpt-oss-120b
```
- The map's keys are dataset **API IDs**, and its values are **LiteLLM** model strings. Only mapped models are ever called.
- If the routed model isn't mapped, the router uses the best mapped model. Answers are labelled "below the quality floor" when that model's quality is under the floor.
- If a call fails (for example, Groq has retired that model or the key is invalid), the error is recorded and the next candidate is tried.
- `ROUTER_FALLBACK_MODEL` is the last resort. It isn't in the dataset, so its impact is reported as **not estimated**.
- Groq retires models often, so check https://console.groq.com/docs/models and https://console.groq.com/docs/deprecations.

### Frontend (Tally)
`frontend/index.html` is a single-file UI with no build step. The backend serves it from the same origin, so no CORS setup is needed. To run it against a backend on a different address, open it with `?api=http://host:port`, or change the URL under **Settings → Backend URL**.

| Screen | Backend calls |
|---|---|
| AI Workspace | `POST /context/conversations` (once per conversation) → `POST /documents/convert` for each attachment (added to the conversation context) → `POST /optimization/run`. The **Details** panel shows the routed model, why it was chosen, quality/performance/eco scores, task categories, the prompt before and after, the context used, and the energy/CO₂e/water estimates. |
| Overview | `GET /analytics/overview` and `GET /analytics/history`: totals and savings vs the baseline, trend charts, model share, recent activity |
| Usage & Impact | the same data, as tokens per period, energy per request, and impact by model. The dataset has no prices, so energy replaces cost. |
| Model Insights | `GET /router/models?output_length=…`: dataset values per model. Models not seen in recent snapshots are hidden. |
| Conversations & Context | `POST /context/build`: the context the backend keeps for the open conversation (pinned instructions, summary, document excerpts, budget) |
| Settings | `GET /health` and `GET /router/dataset/status`: connection status for each component |

Conversation titles and the message list are stored in the browser (localStorage). The history the backend uses for context is stored server-side, under each conversation's `conversation_id`.

No API key is needed. Without one, every component runs on its deterministic Python path, and the router recommends models and estimates impact without calling any model.

### Tests

```bash
pytest backend/tests -q                                    # 49 tests on a synthetic fixture (real-data tests skipped)
MINDSHIFT_REAL_DATASET=backend/data/master_environmental_dataset.csv pytest backend/tests -q   # all 54, incl. real dataset
```

The unit tests use a **synthetic** fixture (`backend/tests/fixtures/sample_dataset.py`) that copies the official column layout. All of its numbers are made up and exist only for testing. The real-data tests are in `test_real_dataset.py`.

## The four components

### 1. Prompt Reorganizer (`backend/components/prompt_reorganizer/`)
1. **Preprocessing (Python):** normalises whitespace, splits the prompt into list items and sentences, protects code blocks, and strips greetings and politeness.
2. **Extraction:** one helper-LLM call returns atomic items as JSON, validated with Pydantic. Without an LLM, a rule-based classifier does the same job.
3. **Organisation (Python):** groups items into Role, Objective, Context, Inputs, Requirements, Constraints, Workflow, Expected Output and Evaluation, keeps the original order, and removes duplicates.
4. **Markdown generation (Python):** templates emit only the sections that have content. Optional items are marked `(optional)`.
5. **Validation:** checks that every number, URL, code block and negation survives, and that keyword coverage is at least 90%. Optionally, an LLM judge confirms the meaning. **On failure the original prompt is returned.** If the prompt is already compact (<25 tokens), or the structured version would be more than 10% longer, the original is kept.

### 2. Document Converter (`backend/components/document_converter/`)
- **Detection by content (magic bytes plus a ZIP manifest check), never by extension.** Supports PDF, DOCX, PPTX, XLSX, CSV, TXT, MD and HTML.
- Conversion uses **MarkItDown** by default. **Docling** is used when installed: for complex PDFs, and for image OCR.
- Cleanup normalises headings, bullets and tables and removes repeated headers. If cleanup would lose any number or table, the raw conversion is returned instead.
- Validation reports text extraction, headings, tables and token counts. It warns that images and diagrams are not converted, rather than claiming full preservation.

### 3. Context Manager (`backend/components/context_manager/`)
- **Storage:** SQLite holds conversations, messages, attached documents and rolling summaries.
- **Analysis:** relevance is scored with embeddings when `EMBEDDING_MODEL` is set, and with lexical cosine similarity otherwise. The analysis also tags user *instructions, decisions and facts*, detects duplicates, and marks decisions that a later user message superseded.
- **Optimisation:** older turns are summarised (by an LLM if configured, extractively otherwise). The summary is only regenerated after 400 or more new tokens.
- **Selection under budget:** it uses `min(input_budget, context_window − output_reserve)`. Items are added in this priority order: pinned user instructions/decisions (verbatim) > recent turns > relevant document chunks > summary. Every exclusion is listed with its reason.
- **Long messages:** a long user message is not pinned whole. Only its instruction, decision and fact sentences are pinned.
- **Validation:** the current request, all pinned instructions and the budget limit are checked. Assistant suggestions are never pinned as user decisions. Short conversations pass through unchanged, because adding structure there would cost more tokens than it saves.

### 4. LLM Router (`backend/components/llm_router/`)
**Dataset loading** (`dataset.py`)
- Columns are resolved by normalised name, so `First AnswerToken (s)` and `First Answer Token (s)` both work. `GET /api/v1/router/dataset/status` shows each column mapping and lists the missing ones.
- Performance and environment values are the mean of the last N snapshots for each (model, length category). Benchmarks use the latest non-missing value.
- The processed table is cached in memory and on disk, keyed by the file's mtime.
- **Missing values stay missing. They are never treated as zero.**
- **Parsing of the official CSV:**
  - Benchmarks are stored as text, such as `"70%"`, `"--"` or `"−11"` with a Unicode minus. Throughput is stored as text such as `"1,079"`. These are converted to numbers, and `--` becomes missing.
  - Dates use the M/D/YYYY format.
  - Descriptive column suffixes such as `LiveCodeBench (Coding)` and the `𝜏²` symbol are matched. Unit suffixes such as `(Wh)` and `(Site, mL)` are kept, so similar columns stay distinct.
- **Retired models:** a model that hasn't appeared in any snapshot during the last `MAX_SNAPSHOT_AGE_DAYS` (default 45) days of the dataset is excluded, and the response says why. This applies to 23 of the 82 models, for example GPT-5.1 and Claude 3.x.
- **Uneven coverage:** the length categories were not sampled over the same period. Extra Long only covers 13 Apr to 7 Jul 2026, while the others run from Sep 2025 to Nov 2026. Each estimate therefore records the snapshot it came from (`length_latest_snapshot`).

**1. Request analysis** (`request_analyzer.py`)
- Multi-label task categories, with weights that sum to 1. The categories are coding, mathematics, reasoning, science, instruction_following, long_context, tool_use, knowledge, vision and general.
- It also estimates complexity, accuracy needs, urgency, and a suggested output length.

**2. Scoring** (`scoring.py`). All scores are in [0, 1], and higher is better.
- **Quality:** a category-weighted mean of min-max normalised benchmarks. If a category's own benchmarks are missing, the Intelligence Index stands in as a proxy, and the response says so. `quality_coverage` gives the share of weight measured directly.
- **Performance:** `1 − minmax(log(TTFT + output_tokens / tokens_per_s))`, which is the estimated response time for the chosen length category.
- **Environment:** uses the Combined scenario for the chosen length category: `1 − (0.4·energy + 0.4·carbon + 0.2·total water)`, each term as `minmax(log)`.

**Global weights** start at quality 0.40, performance 0.20 and environment 0.40, then adjust:
- Complexity moves up to 0.30 from environment to quality.
- High-accuracy wording adds 0.10 to quality.
- Urgency adds 0.15 to performance.
- Users can override the weights with `priorities`.

**3. Selection** (`selector.py`)
- A **quality floor** applies: the candidates' quality quantile at `0.15 + 0.70·complexity`, plus 0.20 when coding, maths, reasoning, science or tool use make up at least half the task, plus 0.10 for high-accuracy wording.
- Among models above the floor, the highest `final_score` wins. This sends simple tasks to small models and complex ones to capable models.
- Models without Combined energy data, or without any quality data, are excluded, and each exclusion comes with a reason.

**4–6. Execution, evaluation and escalation** (`router.py`, `evaluator.py`)
- Execution goes through **LiteLLM** and happens only for models mapped in `ROUTER_MODEL_MAP` with `ENABLE_EXECUTION=true`. A dataset API ID alone never counts as "callable".
- The answer is evaluated with heuristics: not empty, not a refusal, adequate length, code present for coding tasks, and coverage of the requirements. An optional `JUDGE_MODEL` adds an LLM grade.
- Below `ROUTER_QUALITY_THRESHOLD`, the router escalates to a stronger model, up to `ROUTER_MAX_ESCALATIONS` times. The impact of every attempt is added to the total.

### Monitoring and baseline comparison (`backend/monitoring/`, `services/pipeline_service.py`)
Every run is logged to SQLite with token counts, the selected, baseline and executed models, the quality score, and the energy, carbon and water estimates. Only a hash of the prompt is stored, unless `STORE_PROMPT_TEXT=true`. Langfuse and OpenLIT can be switched on through environment variables.

**Baseline** = the original prompt + the full history and documents + the flagship model (highest Intelligence Index; set with `BASELINE_STRATEGY`).
**Optimized** = the reorganised prompt + the managed context + the routed model.

- `Token Reduction (%) = (original − optimized) / original × 100`.
- `Environmental Savings (%) = (baseline − optimized) / baseline × 100`. This is computed per indicator, with the same length category and the same Combined scenario on both sides.

Token reduction and energy savings are reported **separately**. The dataset's per-query energy depends on the model and the *output* length, so fewer input tokens are not converted into an energy figure.

**Pipeline overhead:** helper-LLM calls are estimated from the dataset when the helper model is in it. If it isn't, they are labelled *unmeasured*. `total_pipeline` = generation + overhead.

All environmental figures are labelled **`dataset_estimate`**. They are not measurements of the specific request.

## API (prefix `/api/v1`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, dataset present, LLM/execution flags |
| POST | `/prompts/optimize` | Prompt Reorganizer |
| POST | `/documents/convert` | Multipart upload → Markdown (optional `conversation_id` attaches it to context) |
| POST/GET | `/context/conversations` | Create / list conversations |
| GET/DELETE | `/context/conversations/{id}` | Read / delete a conversation |
| POST | `/context/conversations/{id}/messages` | Add a message |
| POST | `/context/build` | Optimised context for a request |
| POST | `/router/analyze` | Task categories, complexity, suggested length |
| POST | `/router/select` | Ranked models + scores + impact (`execute=true` to call/evaluate/escalate) |
| GET | `/router/models` | Dataset values per model for a length category |
| GET | `/router/dataset/status` | Dataset coverage and column mapping |
| POST | `/optimization/run` | **Full pipeline** |
| GET | `/analytics/overview`, `/analytics/history` | Aggregated savings and run history |
| POST | `/analytics/compare` | Baseline vs optimized for one prompt |

Example:

```bash
curl -X POST localhost:8000/api/v1/optimization/run -H 'content-type: application/json' \
  -d '{"prompt": "Explain the difference between TCP and UDP briefly.", "output_length": "short"}'
```

The response includes:
- `original_prompt`, `optimized_prompt` and `token_statistics`
- `categories`, `global_weights` and `weighting_rules`
- `selected_model` {model, api_id, provider, tier}, `selected_model_scores`, `ranked_models`, `excluded_models`, `baseline_model` and `explanation`
- `environmental_estimates` {selected/baseline per query, savings_vs_baseline, pipeline_overhead, total_pipeline}
- `execution`, `optimization_summary` and `processing_status`

Errors always have the form `{"error": {"code", "message", "details"}}`, with meaningful status codes: 413, 415, 422, 503 when the dataset is missing, and so on.

## Project layout

```
backend/
  main.py                      FastAPI app, CORS, error handling
  core/                        config (env), JSON logging with secret redaction, exceptions, path safety
  llm/client.py                LiteLLM wrapper + structured (Pydantic) output with repair retry
  utils/                       token counting (exact tiktoken for OpenAI models, labelled estimates otherwise)
  components/
    prompt_reorganizer/        preprocess, extractor, organizer, markdown_generator, validator, pipeline
    document_converter/        detector, converter, cleaner, validator, pipeline
    context_manager/           store, analyzer, optimizer, selector, validator, manager
    llm_router/                dataset, request_analyzer, scoring, selector, evaluator, router
  monitoring/metrics.py        run log, analytics, optional Langfuse/OpenLIT
  services/pipeline_service.py orchestrator
  api/routes/                  REST endpoints
  tests/                       pytest suite (+ synthetic fixture)
frontend/index.html            Tally UI (served at /)
```

## Results on the real dataset (dataset-based estimates)

These are `POST /api/v1/router/select` results against the flagship baseline (Claude 4.1 Opus, the highest Intelligence Index among models still active). All figures use the Combined scenario.

| Request | Length | Routed model | Energy / query (routed vs baseline) | Saving |
|---|---|---|---|---|
| "What is the capital of France?" | short | Llama 4 Maverick | 0.084 Wh vs 2.348 Wh | 96.4% |
| FastAPI endpoint with tests and validation | medium | Llama 4 Maverick | 0.136 Wh vs 7.777 Wh | 98.3% |
| Rigorous integral proof and probability | long | Gemini 2.5 Pro (AI Studio) | 2.538 Wh vs 12.369 Wh | 79.5% |

For the maths task, the router picks a much stronger model (quality 0.94 vs 0.40). It doesn't simply minimise energy.

Carbon and water savings come out the same as the energy saving when both models share a host, because the dataset derives them from energy using per-host PUE, WUE and CIF factors.

## Security and reliability
- Uploads are validated by content type and size limit and written to temp files that are always removed. Filenames are sanitised.
- API keys are read from the environment only and are never returned. Logs redact anything that looks like a key.
- Pydantic validates all inputs. CORS is restricted to the origins you configure. LLM calls have timeouts.
- SQLite writes are serialised with a lock. Fallbacks keep the last valid state: the original prompt, the raw conversion, or a recommendation only.

## Known limitations
- Environmental values are per-query dataset estimates for a model and an output-length category, **not** measurements of a live request.
- The router's quality score comes from public benchmarks. It is a proxy for quality on a specific task.
- Image OCR and advanced PDF layouts need the optional `docling` package.
- Token counts are exact only for OpenAI-family models when tiktoken's encodings can be loaded. All other counts are labelled as estimates.

## Data disclosure
- **Dataset:** `master_environmental_dataset.csv`, provided by the MindShift 3.0 organisers. It is not committed to this repo.
- **No external data** is used. The test fixture is synthetic and contains no real values.
- **Libraries:** FastAPI, pandas, LiteLLM, tiktoken, Microsoft MarkItDown, and optionally Docling, Langfuse and OpenLIT.

## Licence
MIT. See [LICENSE](LICENSE).
