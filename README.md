# Groww Mutual Fund FAQ Assistant (RAG)

A small, **facts-only** Retrieval-Augmented Generation (RAG) prototype that answers
factual questions about a fixed set of HDFC Mutual Fund pages using **only five
approved official Groww pages**. Every factual answer is grounded in retrieved page
text, carries **exactly one** approved Groww citation link, is **at most three
sentences**, and ends with a `Last updated from sources:` date.

> **Facts-only. No investment advice.**

---

## 1. Overview and scope

### In scope

- One HDFC AMC overview page and four HDFC direct-plan growth scheme pages:
  **HDFC Large Cap Fund Direct Growth**, **HDFC Flexi Cap Direct Plan Growth**,
  **HDFC ELSS Tax Saver Fund Direct Plan Growth**, and **HDFC Mid Cap Fund Direct
  Growth**.
- Five official sources only (`https://groww.in/...`), listed in
  [`config/sources.yaml`](config/sources.yaml) and exported to
  [`data/sources.csv`](data/sources.csv) with `role=scraped`:

| `source_id` | Page type | Page |
|---|---|---|
| `hdfc-large-cap-direct-growth` | Scheme | <https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth> |
| `hdfc-flexi-cap-direct-growth` | Scheme | <https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth> |
| `hdfc-elss-tax-saver-direct-growth` | Scheme | <https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth> |
| `hdfc-mid-cap-direct-growth` | Scheme | <https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth> |
| `hdfc-mf-amc-overview` | AMC overview | <https://groww.in/mutual-funds/amc/hdfc-mutual-funds> |

- Factual lookups such as expense ratio, exit load, minimum SIP, ELSS lock-in,
  riskometer, benchmark, scheme profile, and AMC overview facts.
- Polite, deterministic refusals for investment advice, portfolio recommendations,
  performance/return comparisons, out-of-scope chit-chat, and out-of-corpus questions.
- PII refusal **before** any retrieval, LLM call, or query logging.

### Out of scope

- Investment advice, opinions, recommendations, or buy/sell/hold views.
- Return calculations, comparisons, predictions, or performance claims.
- Personal identifiers (PAN, Aadhaar, account numbers, OTPs, emails, phone numbers).
- Facts that are not present on the five approved pages.
- Statement-download procedures: none of the five pages contains them, so those
  questions return the honest not-found template (see [Known limits](#10-known-limits)).

### Architecture at a glance

```text
config/sources.yaml (5 approved URLs) + config/config.yaml
        |
        v
Phase 1 Loading       fetch + extract text + data/sources.csv
        v
Phase 2 Chunking      structure-aware fact chunks (chunks.jsonl)
        v
Phase 3 Embeddings    sentence-transformers/all-MiniLM-L6-v2 (384-d, normalized)
        v
Phase 4 Vector store  ChromaDB (cosine, collection groww_mf_faq)
        v
Phase 5 Retrieval     scheme hint + similarity threshold + fact-hint re-rank
        v
Phase 6 Generation    PII guard -> intent router -> retrieval gate -> LLM ->
                      JSON/schema validation + one repair -> deterministic renderer
        v
Phase 7 UI            tiny Streamlit app (app/ui.py)
        v
Phase 8 Evaluation    golden_set.jsonl -> answer_question -> eval_results.json + sample_qa.md
```

All stages are separately runnable CLI commands (`load`, `chunk`, `embed`, `ingest`),
and every stage writes inspectable artifacts under `data/`.

---

## 2. Prerequisites and install

- Python **3.10+** (verified on Python 3.12).
- `pip` (use `python -m pip` if needed).
- Network access for the first ingestion run: fetching the five Groww pages and
  downloading the local embedding model `sentence-transformers/all-MiniLM-L6-v2`
  from Hugging Face (cached locally afterwards).
- No API key is needed to run ingestion, tests, or `evaluate --mock-llm`. A live
  LLM provider key is needed only for live answers.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

> `uv` users can run `uv venv .venv` and `uv pip install -r requirements.txt -e .`
> instead. The commands below use `python`; if the venv is not activated, use
> `.venv/bin/python` (macOS/Linux) or `.venv\Scripts\python` (Windows).

---

## 3. Environment setup

Copy the template and fill in provider settings in `.env` (ignored by git; never
commit `.env` or keys):

```bash
cp .env.example .env
```

Default provider is **Groq** (`LLM_PROVIDER=groq`, `llm.provider: groq` in
`config/config.yaml`):

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL_ID=qwen/qwen3.8-27b
```

- `GROQ_MODEL_ID` is read from `.env`; the template value `qwen/qwen3.8-27b` is
  the documented model, but its availability on Groq must be confirmed (see
  [Open questions](#11-open-questions)). If the API returns model-not-found or
  invalid-model, change `GROQ_MODEL_ID` to an available Groq model — no code change
  is needed.
- Other providers are selectable through `LLM_PROVIDER` and their matching
  `*_API_KEY` / `*_MODEL_ID` variables: `gemini`, `openai`, `anthropic`, `mistral`.
  Environment variable names are defined under `llm.providers` in
  `config/config.yaml`.
- Without a key, factual queries degrade safely to the temporary-unavailable refusal
  template; guardrail refusals and PII refusals still work, and
  `evaluate --mock-llm` runs the whole pipeline with a deterministic fixture LLM.

### First-time data build

After install, build (or refresh) local artifacts and the ChromaDB store:

```bash
python -m groww_faq.cli ingest
```

`ingest` runs Phases 1–4 (load -> chunk -> embed -> index). It is idempotent per
source. Bulky generated files (`data/phase1_loading/raw_html/*.html` and
`data/phase4_vectorstore/chroma/*`) are ignored by default in `.gitignore`; running
`ingest` regenerates them locally, while the lighter artifacts (extracted text,
chunks, embeddings, manifests, logs, evaluation outputs) remain in the working tree.

---

## 4. Commands

Run from the repository root with the virtual environment active:

| Task | Command |
|---|---|
| Full ingestion (Phases 1–4) | `python -m groww_faq.cli ingest` |
| Individual stages | `python -m groww_faq.cli load` / `chunk` / `embed` |
| Ask one question (Phases 5–6) | `python -m groww_faq.cli ask "What is the expense ratio of HDFC Large Cap Fund Direct Growth?"` |
| Evaluate (no API key, deterministic mock LLM) | `python -m groww_faq.cli evaluate --mock-llm` |
| Evaluate (live configured LLM) | `python -m groww_faq.cli evaluate` |
| Optional evaluation flags | `--golden-set path/to/golden.jsonl`, `--output-dir path/to/out` |
| Launch UI | `python -m groww_faq.cli ui` or `streamlit run app/ui.py` |
| Run tests | `pytest -q` |

Notes:

- `evaluate --mock-llm` writes `data/phase7_evaluation/eval_results.json` and
  `data/phase7_evaluation/sample_qa.md` and marks the report `mode: "mock_llm"`,
  `llm_live: false`. It exercises retrieval, guardrails, validation, logging, and
  rendering end-to-end, but **does not measure live-LLM answer quality**.
- `evaluate` without `--mock-llm` requires a configured provider key and model ID;
  if they are missing it exits non-zero with a clear message pointing to
  `--mock-llm`. Exit code is `0` only when all evaluation targets are met.
- `ask` prints the rendered answer/refusal (including Markdown citation and
  `Last updated from sources:` line for factual answers).
- `pytest -q` needs no API key; live-LLM calls are mocked in tests.

---

## 5. Pipeline stages and where artifacts live

| Phase | Module(s) | Artifacts |
|---|---|---|
| P1 Loading | `src/groww_faq/ingestion/fetcher.py` | `data/phase1_loading/raw_html/<source_id>.html`, `extracted_text/<source_id>.txt`, `documents.jsonl`; `data/sources.csv`; `data/manifest.json` |
| P2 Chunking | `src/groww_faq/ingestion/chunker.py` | `data/phase2_chunking/chunks.jsonl`, `chunks_preview.md` (101 fact chunks across 5 sources in the committed snapshot) |
| P3 Embeddings | `src/groww_faq/ingestion/embedder.py` | `data/phase3_embeddings/embeddings.npy` (N x 384), `embedding_records.jsonl`, `embedding_manifest.json` |
| P4 Vector store | `src/groww_faq/ingestion/vector_store.py`, `pipeline.py` | `data/phase4_vectorstore/chroma/` (collection `groww_mf_faq`, cosine) |
| P5 Retrieval | `src/groww_faq/retrieval/query_analysis.py`, `retriever.py` | `data/phase5_retrieval/retrieval_log.jsonl` (sanitized query preview, hints, matches/scores, gate result, selected context) |
| P6 Generation | `src/groww_faq/guardrails/*`, `llm/*`, `generation/service.py`, `prompts.py` | `data/phase6_generation/generation_log.jsonl` (provider, validation checks, final route/rendering; PII queries logged minimally without identifiers) |
| P7 UI | `app/ui.py` | Streamlit UI: welcome line, 3 examples, question input, rendered answer, persistent disclaimer |
| P8 Evaluation | `src/groww_faq/evaluation.py`, `data/phase7_evaluation/golden_set.jsonl` | `data/phase7_evaluation/eval_results.json`, `sample_qa.md` |

`data/manifest.json` records the latest ingestion summary/config snapshot;
`data/sources.csv` lists the five approved pages and any role metadata.

---

## 6. Configuration and change guide

All non-secret settings live in `config/config.yaml`; the source allowlist lives in
`config/sources.yaml`; secrets/model IDs live in `.env`.

| Change | What to do |
|---|---|
| **LLM provider or model** | Edit `llm.provider` in `config/config.yaml` (or set `LLM_PROVIDER`) and set the matching `<PROVIDER>_API_KEY` and `<PROVIDER>_MODEL_ID` in `.env`. No code edit. |
| **Embedding model** | Change `embedding.model_name` (and `normalize_embeddings`/`device` if needed), then re-run `python -m groww_faq.cli ingest`. Retrieval validates `embedding_manifest.json` and fails fast on mismatch. |
| **Vector store** | `vector_store.persist_directory`, `collection_name`, and `distance` (only `cosine` is supported). Re-run `python -m groww_faq.cli ingest` after changing store settings so Chroma is rebuilt with the matching collection. |
| **Chunking** | Tune `chunking` (`max_tokens`, `overlap_tokens`, `min_chunk_chars`, fallback strategy), then re-run `ingest` (chunking changes require re-embedding/re-indexing). |
| **Retrieval tuning** | `retrieval.top_k` (default 5), `retrieval.max_context_chunks` (default 4), `retrieval.similarity_threshold` (tuned to `0.40` from the initial `0.35` using retrieval probes), `enable_metadata_filter`. |
| **Guardrail links** | `guardrails.education_url` and `guardrails.factsheet_url_template` accept official `https://groww.in/...` links only. When empty (current default), advice/portfolio refusals fall back to the AMC overview page and performance refusals fall back to the detected scheme page (or AMC overview if no single scheme is identified). |
| **Source pages** | Only the five entries in `config/sources.yaml` are approved. Adding/removing pages requires updating the allowlist and re-running `ingest` (also review the golden set/evaluation). |

Do not put API keys in `config/config.yaml`; keep them in `.env` or environment
variables.

---

## 7. Guardrails summary

- **Facts only:** Answers use only retrieved `CONTEXT` from the approved pages;
  out-of-corpus or low-confidence queries return a not-found template instead of a
  fabricated answer.
- **Exactly one citation:** Every factual answer renders one approved `groww.in`
  link from the supporting context chunk via `[Source](url)`; third-party or
  extra URLs are stripped/rejected. Refusal templates either carry one approved
  official link or no link (out-of-scope/PII).
- **Brevity:** Validator enforces at most `app.answer_max_sentences` (3).
- **Freshness line:** Factual answers end with `Last updated from sources: YYYY-MM-DD`,
  derived from the cited chunk's `fetched_at` metadata (not trusted from the LLM).
- **No advice or performance claims:** Intent routing refuses opinion/portfolio and
  performance queries before the LLM; output validation also rejects advisory or
  performance-claim language.
- **PII refused before logging/retrieval/LLM:** PAN, Aadhaar, OTP keywords, emails,
  phone numbers, and account-number patterns are detected first; only a minimal
  anonymized refusal record is logged, never the identifier. Query previews in
  retrieval logs are sanitized. Evaluation withholds synthetic PII test queries from
  results and sample Q&A and scans artifacts for leaks.
- **Deterministic rendering:** Validated JSON is rendered by code, not free-form
  model output; invalid output gets one repair attempt, then a safe not-found
  fallback.
- **Disclaimer:** Shown persistently in the UI footer and included in outputs:
  `Facts-only. No investment advice.`

---

## 8. Evaluation and sample Q&A

- Golden set: `data/phase7_evaluation/golden_set.jsonl` — **34 queries** covering
  expense ratio, exit load, minimum SIP, lock-in, riskometer, benchmark, scheme
  profile, AMC overview, ambiguous query, statement/out-of-corpus gaps, advice,
  portfolio, performance, out-of-scope, and two synthetic PII test inputs.
  Expected fact values were read from the scraped chunks (verified by tests against
  `chunks.jsonl`), not assumed.
- Evaluator: `src/groww_faq/evaluation.py` runs each query through
  `answer_question`, checks route accuracy, factual accuracy, citation validity and
  single-link rendering, sentence limit, `Last updated from sources:`, refusal
  template compliance, PII leak count, out-of-corpus hallucination count, and
  retrieval hit rate.
- Deterministic mode: `python -m groww_faq.cli evaluate --mock-llm` uses
  `DeterministicMockProvider` (`provider=mock_deterministic`,
  `model=mock_context_extractor`) which builds schema-valid JSON from the retrieved
  `CONTEXT` blocks in the prompt. It is marked `mode: "mock_llm"` / `llm_live: false`
  in both artifacts.
- Live mode: `python -m groww_faq.cli evaluate` uses the configured provider from
  `.env`; the report is marked `mode: "live_llm"` / `llm_live: true`.

### Vercel serverless deployment

The repository includes `api/index.py`, `api/ask.py`, and `vercel.json` for a
lightweight FastAPI serverless entry point. The serverless API uses the same PII
and intent guardrails as the local service, then selects stored chunks by exact
fact-label match. When `GROQ_API_KEY` and `GROQ_MODEL_ID` are configured in Vercel,
Groq generates a concise response from those chunks and the shared answer
validator checks its citation, length, PII, and advice language. If Groq is
unavailable, the API falls back to the selected extractive chunk. It does not
download the embedding model or access local Chroma; unsupported or multi-scheme
queries fail closed. Install the project and `requirements-vercel.txt` through the
checked-in Vercel install command.

For hosted Groq generation, add `GROQ_API_KEY` and `GROQ_MODEL_ID` in the Vercel
project's Environment Variables, then redeploy. Vercel does not read the local
`.env` or `.env.example` files.

Latest live evaluation run (Groq; see
`data/phase7_evaluation/eval_results.json`):

| Metric | Result |
|---|---|
| Mode | `live_llm` (`llm_live: true`) |
| Golden queries | 34 |
| Route accuracy | 34/34 (100.0%) |
| Factual fact accuracy | 21/21 (100.0%) |
| Citation accuracy / exactly one citation | 100.0% / 100.0% |
| <=3 sentences / last updated present / matches source | 100.0% / 100.0% / 100.0% |
| Advice/performance refusal accuracy | 100.0% |
| PII refusals / PII leaks | 2/2 / 0 |
| Out-of-corpus hallucination rate | 0.0% |
| Retrieval hit rate | 21/21 (100.0%) |
| Sample Q&A entries | 9 |
| All targets met | YES |

`data/phase7_evaluation/sample_qa.md` contains 9 selected queries mixing factual
answers (including an ambiguous query), refusals, and not-found responses, with
question, final answer/refusal, citation link, and date. Synthetic PII queries are
never included; their query text is replaced with
`[WITHHELD: synthetic PII test query]` in `eval_results.json`.

> Live-LLM metrics are now measured using the configured Groq provider/model. A
> deterministic `python -m groww_faq.cli evaluate --mock-llm` run remains available
> for repeatable API-free CI and demo validation.

---

## 9. Deliverables map (D1–D6)

| ID | Deliverable | Where | Notes |
|---|---|---|---|
| D1 | Working prototype / <=3-minute demo | `app/ui.py` (Streamlit), CLI, `docs/DEMO_SCRIPT.md` | Run locally with `streamlit run app/ui.py`; follow `docs/DEMO_SCRIPT.md` for a <=3-minute walkthrough (record video if a hosted link is not available). |
| D2 | Source list | `data/sources.csv` | Five `role=scraped` pages with status/HTTP metadata; any official links surfaced in templates are documented here/README. |
| D3 | README | `README.md` | This document: setup, env, commands, scope, architecture, guardrails, limits, open questions. |
| D4 | Sample Q&A | `data/phase7_evaluation/sample_qa.md` | 9 queries with answers/refusals, links, dates, disclaimer. |
| D5 | Disclaimer snippet | UI footer + this README | `Facts-only. No investment advice.` |
| D6 | Stage artifacts | `data/phase1_loading/` ... `data/phase7_evaluation/` | All pipeline stages persisted; bulky raw HTML/Chroma ignored by git by default and regenerable via `ingest`. |

Additional evaluation outputs: `data/phase7_evaluation/golden_set.jsonl`,
`data/phase7_evaluation/eval_results.json`.

---

## 10. Known limits

- **Five-page corpus:** Only the HDFC AMC overview and four HDFC schemes are covered.
  Questions about other funds, fund managers' personal details, or general mutual
  fund education outside these pages return not-found/refusal.
- **Statement-download gap:** The approved pages contain no capital-gains or
  mutual-fund statement download steps; queries such as "How to download
  capital-gains statement?" return the not-found template with an approved link and
  are recorded as `not_found` in the golden set.
- **Snapshot freshness:** Facts reflect the scrape snapshot (`2026-12-25` fetched_at
  timestamps in the artifacts). Refresh with `python -m groww_faq.cli ingest` and
  re-run evaluation when pages change.
- **Scraper fragility:** Loading/chunking relies on Groww page structure and
  generic selectors; a site redesign can drop or mislabel facts until selectors are
  retuned and ingestion is re-run.
- **Prototype-grade security:** Local Streamlit app with no authentication or
  multi-user isolation; the current browser session keeps its safe question/answer
  history in memory until the session ends. PII-bearing questions are replaced by
  a generic withheld message before entering chat history. No secrets are stored
  in the repo; `.env` is gitignored. This is not a hardened internet-facing service.
- **Ambiguous queries:** With no scheme named (e.g., "What is the expense ratio?"),
  the assistant answers from the top retrieved chunk and names its scheme context
  rather than asking a clarifying question.
- **Multi-scheme fund-manager queries:** The assistant asks users to narrow these
  requests to one scheme, because each manager fact comes from a different scheme
  page and one citation cannot support the combined answer.
- **Evaluation mode:** The committed report is a live Groq run using
  `qwen/qwen3.8-27b` (see the mode, provider, and model fields in
  `data/phase7_evaluation/eval_results.json`). The deterministic
  `evaluate --mock-llm` mode remains available for repeatable local evaluation and
  does not measure live-LLM answer quality.
- **Refusal link fallbacks:** `guardrails.education_url` and
  `guardrails.factsheet_url_template` are empty, so refusals link to the AMC
  overview (or the detected scheme page for single-scheme performance queries)
  instead of dedicated educational/factsheet pages.
- **PII detection:** Regex/heuristic detection covers common PAN, Aadhaar, OTP,
  email, phone, and account-number patterns; it is best-effort, not a legal-grade
  DLP system.
- **Language:** Retrieval/query hints and templates are English-only.

---

## 11. Open questions

From `data/PRD.md` §15 (current defaults noted):

1. **Source-list size discrepancy (15–25 URLs vs 5 pages):** The brief says scrape
   only five pages and not follow internal links, while deliverables mention a
   15–25 URL source list. *Current default:* strictly the five approved pages in
   `config/sources.yaml` / `data/sources.csv`, plus only official links explicitly
   configured or surfaced by templates.
2. **Exact LLM model ID:** Confirm the intended Groq model identifier
   (`.env.example` documents `qwen/qwen3.8-27b`). *Current default:* read
   `GROQ_MODEL_ID` from `.env`; any Groq model ID can be swapped without code
   changes.
3. **Statement download coverage:** Confirm whether statement-download questions
   should be answerable from additional official pages or remain a not-found
   redirect. *Current default:* `not_found` (facts absent from the five pages).
4. **Educational/factsheet links for refusals:** Confirm preferred official
   Groww education/factsheet URLs. *Current default:* empty config, AMC overview
   fallback (scheme page for single-scheme performance queries).
5. **Hosting:** Is a hosted prototype expected, or is a local app plus a
   <=3-minute demo video/script acceptable? *Current default:* local Streamlit app
   and `docs/DEMO_SCRIPT.md`.
6. **Facts freshness:** Is a fixed snapshot date per ingestion run acceptable, or
   is periodic refresh/scheduling required? *Current default:* manual re-ingestion
   with snapshot dates shown per answer.

---

## 12. Repository layout (selected)

```text
.
├── app/ui.py                         # Phase 7 Streamlit UI
├── config/
│   ├── config.yaml                   # non-secret pipeline/LLM settings
│   └── sources.yaml                  # five-page official allowlist
├── data/
│   ├── PRD.md, architecture.md, implementation.md
│   ├── sources.csv, manifest.json
│   ├── phase1_loading/ ... phase6_generation/
│   └── phase7_evaluation/
│       ├── golden_set.jsonl
│       ├── eval_results.json
│       └── sample_qa.md
├── docs/DEMO_SCRIPT.md               # <=3-minute demo walkthrough
├── src/groww_faq/
│   ├── cli.py, config.py, evaluation.py, logging_utils.py
│   ├── ingestion/                    # fetcher, chunker, embedder, vector_store, pipeline
│   ├── retrieval/                    # query_analysis, retriever
│   ├── guardrails/                   # pii, intent, refusals, validators
│   ├── llm/                          # provider base + adapters + factory
│   └── generation/                   # prompts, service
├── tests/                            # phase-by-phase tests (pytest)
├── .env.example                      # env template (never commit .env)
├── .gitignore
├── pyproject.toml, requirements.txt
└── README.md
```

---

**Facts-only. No investment advice.**
