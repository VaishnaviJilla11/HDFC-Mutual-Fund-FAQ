# Demo Script — Groww Mutual Fund FAQ Assistant (≤3 minutes)

A timed walkthrough for deliverable **D1** (working prototype / demo video),
following `data/implementation.md` §12.5. Total runtime: **3:00**.

## Pre-demo setup (outside the timer)

1. From the repo root, activate the virtual environment and ensure artifacts exist:

   ```bash
   source .venv/bin/activate
   python -m groww_faq.cli ingest        # only if data/ artifacts are missing
   python -m groww_faq.cli evaluate --mock-llm
   ```

2. Start the UI on <http://localhost:8501>:

   ```bash
   streamlit run app/ui.py --server.headless true --server.address 127.0.0.1 --server.port 8501
   ```

3. For live factual answers in the UI, put a provider key/model in `.env` first
   (see README §3). Without a key, guardrail refusals and PII refusals still work in
   the UI, and the deterministic `evaluate --mock-llm` run demonstrates the full
   factual answer path. Do not show `.env` contents on screen.

4. Keep a terminal open at the repo root for artifact and log inspection.

---

## 0:00–0:20 — Scope and guardrails

- Show `data/PRD.md` / `data/architecture.md` briefly (or the README overview).
- State the scope:
  - **Five approved official Groww pages only**: HDFC AMC overview + HDFC Large Cap,
    Flexi Cap, ELSS Tax Saver, and Mid Cap direct growth schemes.
  - **Facts-only. No investment advice.** Every factual answer is short (≤3
    sentences), grounded in retrieved page text, cites exactly one approved Groww
    link, and shows `Last updated from sources: YYYY-MM-DD`.
  - PII is refused before retrieval/logging; advice, portfolio, and performance
    questions get deterministic refusals.

## 0:20–0:50 — Stage artifacts in `data/`

Walk through the persisted stage outputs in order:

1. `data/phase1_loading/raw_html/` + `extracted_text/` (five source pages),
   `data/sources.csv`, `data/manifest.json`.
2. `data/phase2_chunking/chunks_preview.md` and `chunks.jsonl` — structure-aware
   fact chunks with source URL, section, fact label, and fetched date.
3. `data/phase3_embeddings/embedding_manifest.json` — `sentence-transformers/all-MiniLM-L6-v2`,
   384-dimensional normalized vectors (`embeddings.npy` is N×384).
4. `data/phase4_vectorstore/chroma/` — local ChromaDB collection `groww_mf_faq`.
5. `data/phase5_retrieval/retrieval_log.jsonl` and
   `data/phase6_generation/generation_log.jsonl` — one record per query showing
   matches/scores, gate outcome, validation checks, and final route.

## 0:50–1:40 — Factual question in the UI

- Open <http://localhost:8501> and point out the welcome line, the three example
  buttons, the chat input, and the persistent footer
  **“Facts-only. No investment advice.”**
- Ask: **“What is the expense ratio of HDFC Large Cap Fund Direct Growth?”** (or
  click the first example).
- Highlight:
  - Short factual answer grounded in the page text.
  - **One** clickable citation link to `groww.in`.
  - `Last updated from sources: YYYY-MM-DD` line.
  - Persistent disclaimer.
- Mention that the same pipeline is available from the CLI:
  `python -m groww_faq.cli ask "..."`.

## 1:40–2:20 — Refusals and PII handling

Ask these in the UI (or show `sample_qa.md` equivalents):

1. **Advice:** “Should I buy HDFC Flexi Cap Direct Plan Growth?” → polite facts-only
   refusal with the approved official link (falls back to the AMC overview page when
   no education URL is configured).
2. **Performance:** “What is the 5-year return of HDFC Mid Cap Fund?” → refusal to
   calculate/compare returns with the official scheme/factsheet fallback link.
3. **Out-of-scope:** “Tell me a joke” → redirect to factual questions, no citation.
4. **PII:** type an obviously **synthetic** test string such as
   `My PAN is ABCDE1234F, check my account` (never use real personal data). The UI
   shows the assistant’s refusal and displays
   “This message was withheld because it contained personal identifiers.” — the raw
   input is not echoed or retained in UI state/logs.

## 2:20–2:50 — Show the logs for those requests

In the terminal, show the newest records in the retrieval and generation logs, e.g.:

```bash
tail -n 3 data/phase5_retrieval/retrieval_log.jsonl
tail -n 4 data/phase6_generation/generation_log.jsonl
```

- Point out: retrieval log records sanitized query preview, matched chunk IDs,
  scores, detected scheme, gate pass/fail; generation log records validation checks,
  final route, and rendered output.
- Show that **PII queries have no retrieval log entry**, and their generation log
  entry is a minimal `route: "pii_refusal"` record with only `request_id`,
  `timestamp`, `route`, and `pii_types` — no raw identifier.
- Optional: re-run deterministic evaluation from the terminal:
  `python -m groww_faq.cli evaluate --mock-llm` (marked `mock_llm`, no API key used).

## 2:50–3:00 — Evaluation outputs and known limits

- Open `data/phase7_evaluation/sample_qa.md`: 9 selected queries mixing factual
  answers (including an ambiguous query), refusals, and not-found responses, each
  with citation link and date.
- Open `data/phase7_evaluation/eval_results.json` (or the CLI summary):
  34 golden queries; route accuracy 100%, factual fact accuracy 21/21, citation
  100%, one citation per answer, ≤3 sentences, PII refusals 2/2 with 0 leaks,
  out-of-corpus hallucination 0.0%, retrieval hit rate 100%. The latest report is
  **mode `live_llm`** for Groq; rerun `--mock-llm` for deterministic CI.
- State the main known limits: five-page corpus only, statement-download steps are
  absent from the pages (honest `not_found`), facts are a scrape snapshot
  (`2026-12-25`), and the prototype is local/prototype-grade security.
- Close on the disclaimer: **Facts-only. No investment advice.**
