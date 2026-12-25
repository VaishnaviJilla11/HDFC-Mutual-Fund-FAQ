# Product Requirements Document (PRD)
## Groww Mutual Fund FAQ Assistant (RAG-based)

| Field | Value |
|---|---|
| Document status | Draft v1.0 |
| Source | `problemstmt.txt` (transcript of *Working Session – 1st Nov – Groww Chat bot*) |
| Product | Groww Mutual Fund FAQ Assistant |
| Platform | Groww app (web/notebook prototype for demo) |
| Last updated | 24 Dec 2026 |

---

## 1. Overview

Build a small, **facts-only FAQ assistant** for Groww that answers questions about a limited set of HDFC Mutual Fund schemes. The assistant uses **only five approved official Groww pages** as its knowledge source (one AMC overview page and four scheme pages), cites exactly **one source link** in every answer, and **never gives investment advice**.

The assistant is a **RAG (Retrieval-Augmented Generation) demo**. Each pipeline stage — data loading, chunking, embedding, vector storage, retrieval, and generation — must persist its inputs and outputs explicitly so that the working of every stage can be inspected and shown.

---

## 2. Problem Statement

Retail investors comparing mutual fund schemes repeatedly ask simple factual questions: What is the expense ratio? What is the exit load? What is the minimum SIP? What is the ELSS lock-in? What is the riskometer level or benchmark? How do I download my capital-gains statement?

Today these answers are scattered across scheme pages, and users may encounter third-party blogs, screenshots, or advice-oriented content. There is a need for a small assistant that:

- Answers **only factual queries** about the approved mutual fund schemes.
- Uses **only official public pages** as its source of truth.
- Gives **one clear citation link** with every answer.
- **Politely refuses** opinionated or portfolio questions.
- Protects user privacy by **not accepting or storing PII**.
- Avoids **performance claims** and directs users to the official factsheet instead.

A secondary audience is Groww's support and content teams, who can use the same tool to answer repetitive mutual fund questions consistently.

---

## 3. Goals and Objectives

| ID | Goal | Measure of success |
|---|---|---|
| G1 | Provide accurate factual answers about the approved AMC and four schemes | Correct answer grounded in the five approved pages for all sample and golden-set queries |
| G2 | Make every answer verifiable | 100% of factual answers include exactly one valid source link |
| G3 | Keep the assistant safe and compliant | 100% refusal on opinionated/portfolio queries; zero PII accepted or stored; zero performance claims or return comparisons |
| G4 | Be transparent and concise | Answers are ≤3 sentences and include `Last updated from sources: <date>` |
| G5 | Demonstrate RAG clearly | Every pipeline stage has persisted, inspectable artifacts (raw pages, chunks, embeddings, vector store, retrieval logs, generator output) |
| G6 | Remain easy to change | Embedding model, vector DB, and LLM provider/model are externalized in a config file and `.env` |

### Non-goals

- Not a financial advisor, recommender, or portfolio analyser.
- Not a general-purpose mutual fund or stock chatbot.
- Not an account-management or transaction tool.
- Not a scraper for the entire Groww website or for internal links found on the five pages.

---

## 4. Target Users

| Persona | Needs | Interaction |
|---|---|---|
| **Retail investor comparing schemes** | Quick, trustworthy facts about HDFC schemes (expense ratio, exit load, minimum SIP, lock-in, riskometer, benchmark, statement download process) | Types a natural-language factual question; reads a short answer with one source link |
| **Support / content team member** | Consistent, citable answers for repetitive mutual fund queries; a demo of how the RAG pipeline works | Uses the assistant and inspects stage-wise stored outputs |

---

## 5. Scope

### 5.1 In Scope

1. **Approved source corpus — exactly these five pages:**

   | # | Page type | Scheme / Page | URL |
   |---|---|---|---|
   | 1 | AMC overview | HDFC Mutual Fund | https://groww.in/mutual-funds/amc/hdfc-mutual-funds |
   | 2 | Large Cap | HDFC Large Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth |
   | 3 | Flexi Cap | HDFC Flexi Cap Direct Plan Growth | https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth |
   | 4 | ELSS (tax saver) | HDFC ELSS Tax Saver Fund Direct Plan Growth | https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth |
   | 5 | Mid Cap | HDFC Mid Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth |

   - Scrape and store **only these five pages**.
   - **Do not follow or scrape links internal to these pages.**

2. **Factual query categories:**
   - Expense ratio
   - Exit load
   - Minimum SIP (and related minimum investment amounts where stated)
   - Lock-in period (ELSS)
   - Riskometer / risk level
   - Benchmark
   - How to download statements / capital-gains statements (if covered by the approved pages)
   - Other facts explicitly present on the five approved pages

3. **Answering behavior:**
   - Factual answers grounded strictly in retrieved content from the approved pages.
   - Exactly **one** clear citation link per answer.
   - Answers of **≤3 sentences**.
   - `Last updated from sources: <date>` appended to answers.

4. **Refusal behavior:**
   - Opinionated or portfolio questions (e.g., "Should I buy/sell?", "Which fund is better for me?").
   - Requests for performance claims, return calculations, or comparisons.
   - Requests involving PII.
   - Questions whose answer cannot be found in the approved sources.

5. **Tiny UI:**
   - Welcome line.
   - Three example questions.
   - Note: **"Facts-only. No investment advice."**
   - Answer display with one citation link and last-updated date.

6. **Phased RAG pipeline with explicit stage-wise data storage:**
   - Data Loading
   - Data Chunking
   - Data Embedding
   - Vector Storage (ChromaDB)
   - Data Retrieval
   - LLM Generation (Groq default)

7. **Configurability:**
   - Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
   - Vector DB: ChromaDB
   - LLM: Groq with model ID read from `.env` (stated model: `qwen/qwen3.8-27b`)
   - Provider support/swappability for Gemini, OpenAI, Anthropic, and Mistral

### 5.2 Out of Scope

- Investment advice, recommendations, portfolio construction, or suitability analysis.
- Return calculations, return comparisons, or performance projections.
- Fetching third-party blogs, screenshots, or backend/app data.
- Scraping internal links from the five approved pages, or any additional Groww pages.
- User accounts, authentication, KYC, transactions, or personalised data.
- Accepting, storing, or processing PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers.
- Real-time or intraday data feeds.

---

## 6. Functional Requirements

### 6.1 Data Ingestion and Source Management

| ID | Requirement | Priority |
|---|---|---|
| FR-1 | The system shall scrape the five approved URLs listed in §5.1 and no others. | Must |
| FR-2 | The scraper shall not follow hyperlinks found inside the five pages. | Must |
| FR-3 | For each source page, the system shall persist the raw fetched HTML, the cleaned/extracted text, and metadata (URL, page title, scheme name, page type, fetch timestamp, content hash). | Must |
| FR-4 | The system shall write a canonical source list (CSV/MD) covering every URL used. | Must |
| FR-5 | Ingestion shall be repeatable/idempotent, with clear handling of network failures and timeouts. | Should |
| FR-6 | Only official public Groww pages shall be used; no third-party blogs, screenshots, or backend data. | Must |

### 6.2 Chunking

| ID | Requirement | Priority |
|---|---|---|
| FR-7 | The system shall apply a chunking strategy suited to the structure of the scraped data (e.g., fact/section-aware chunks preserving scheme context). The strategy may be decided/tuned by the AI coding agent after inspecting the actual pages. | Must |
| FR-8 | Every chunk shall carry metadata sufficient to produce a citation: source URL, scheme/page name, section or fact label, and fetch date. | Must |
| FR-9 | Chunk text and chunk metadata shall be persisted in an inspectable artifact (e.g., JSONL). | Must |
| FR-10 | Chunking configuration (e.g., size, overlap, strategy) shall be documented and configurable. | Should |

### 6.3 Embeddings and Vector Store

| ID | Requirement | Priority |
|---|---|---|
| FR-11 | The ingestion pipeline shall generate embeddings using `sentence-transformers/all-MiniLM-L6-v2`, unless overridden in config. | Must |
| FR-12 | Embeddings shall be persisted explicitly alongside chunk IDs so the embedding stage can be shown independently. | Must |
| FR-13 | Chunks and their embeddings/metadata shall be indexed in ChromaDB (persistent store). | Must |
| FR-14 | Embedding model and vector DB choices shall be defined in a config file so they can be changed. | Must |
| FR-15 | Ingestion shall record the embedding model name and version used, and retrieval shall use the same embedding model and vector store as ingestion. | Must |

### 6.4 Retrieval

| ID | Requirement | Priority |
|---|---|---|
| FR-16 | The system shall embed the user query with the same embedding model used at ingestion and retrieve the most relevant chunks from the configured vector store. | Must |
| FR-17 | Retrieval shall support returning top-k results with similarity scores, and optionally filtering by scheme/page metadata. | Should |
| FR-18 | Retrieved chunks (query, matches, scores, source metadata) shall be logged/persisted for each query so the retrieval stage can be demonstrated. | Must |
| FR-19 | If no sufficiently relevant chunk is found, the system shall not fabricate an answer; it shall respond with a polite "not found in approved sources" message and a relevant official link. | Must |

### 6.5 Guardrails, Generation, and Citation

| ID | Requirement | Priority |
|---|---|---|
| FR-20 | The system shall answer factual queries only, using only the retrieved content from the approved pages. | Must |
| FR-21 | Every factual answer shall contain exactly **one** clear source citation link pointing to the approved page supporting the answer. | Must |
| FR-22 | Answers shall be at most **three sentences** and shall include `Last updated from sources: <date>`. | Must |
| FR-23 | Opinionated/portfolio questions (e.g., "Should I buy/sell?", "Which is better for me?") shall be refused with a polite, facts-only message and a relevant educational link. | Must |
| FR-24 | Performance/return queries shall not compute or compare returns; the assistant shall link to the official factsheet if asked. | Must |
| FR-25 | The system shall detect and refuse/block PII (PAN, Aadhaar, account numbers, OTPs, emails, phone numbers) and must not store it. | Must |
| FR-26 | The LLM shall be configurable: default provider Groq with the model ID loaded from `.env` (`qwen/qwen3.8-27b` as stated); the architecture shall allow Gemini, OpenAI, Anthropic, and Mistral to be plugged in. | Must |
| FR-27 | API keys and secrets shall be read from `.env` and never committed or displayed. | Must |
| FR-28 | Pre- and post-generation validation shall verify citation presence, sentence limit, disclaimer presence, and absence of advice/performance claims. | Should |

### 6.6 User Interface

| ID | Requirement | Priority |
|---|---|---|
| FR-29 | The UI shall show a welcome line, three example factual questions, and the note "Facts-only. No investment advice." | Must |
| FR-30 | The UI shall display the answer, exactly one clickable source link, and the `Last updated from sources:` date. | Must |
| FR-31 | The UI shall display refusals/not-found responses clearly without showing a fabricated citation. | Must |
| FR-32 | Example questions shall cover factual categories, e.g., "What is the expense ratio of HDFC Large Cap Fund Direct Growth?", "What is the lock-in period for HDFC ELSS Tax Saver Fund Direct Plan Growth?", "What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?" | Must |

### 6.7 Demo Transparency and Operations

| ID | Requirement | Priority |
|---|---|---|
| FR-33 | Each RAG stage shall persist its data explicitly (stage input/output artifacts under `data/`), so it can be shown during the demo. | Must |
| FR-34 | A pipeline run manifest/log shall record stage status, timestamps, configuration, and counts. | Should |
| FR-35 | The prototype shall be runnable locally from README instructions. | Must |

---

## 7. Configuration Requirements

| Setting | Required value / behavior |
|---|---|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector database | ChromaDB |
| Default LLM provider | Groq (API key from `.env`) |
| Default LLM model | `qwen/qwen3.8-27b` — model ID read from `.env` |
| Alternative LLM providers | Gemini, OpenAI, Anthropic, Mistral (selectable/swappable via config) |
| Retrieval embedding model | Same as ingestion |
| Retrieval vector DB | Same as ingestion |
| Chunking configuration | Strategy/size/overlap defined in config; strategy decided based on actual data |
| Secrets | Stored only in `.env`; `.env` excluded from version control |

All of the above must be changeable through configuration rather than code edits.

---

## 8. Non-Functional Requirements

| ID | Requirement |
|---|---|
| NFR-1 | **Grounding & accuracy:** Answers must be supported by retrieved content from the five approved pages; no unsupported claims. |
| NFR-2 | **Citation reliability:** 100% of factual answers include one valid citation link from the approved URL set. |
| NFR-3 | **Brevity:** Factual answers ≤3 sentences (excluding the `Last updated from sources:` line). |
| NFR-4 | **Privacy:** No PII is accepted, echoed, logged, or stored. |
| NFR-5 | **Transparency:** Source list, timestamps, and stage-wise RAG artifacts are available for inspection. |
| NFR-6 | **Reproducibility:** Pipeline can be re-run to regenerate stage outputs from the config. |
| NFR-7 | **Maintainability:** Provider, model, embedding, and vector-store settings are configurable; ingestion and retrieval share the same embedding/store configuration. |
| NFR-8 | **Performance:** Interactive query response should complete within a few seconds on a local demo setup (target ≤10s excluding cold model start). |
| NFR-9 | **Safety:** Refusal paths take precedence over answering whenever advice, portfolio, performance, or PII concerns are detected. |
| NFR-10 | **Cost:** Free/local embedding model and persistent local ChromaDB; LLM usage through configured provider key. |

---

## 9. Guardrails and Behavior Matrix

| Query type | Example | Required behavior |
|---|---|---|
| Factual (in-scope) | "Expense ratio of HDFC Mid Cap Fund Direct Growth?" | Answer in ≤3 sentences using retrieved facts + one citation link + `Last updated from sources: <date>` |
| Opinion / advice | "Should I buy HDFC Flexi Cap?" | Polite refusal stating the assistant provides facts only, not advice; include a relevant educational link |
| Portfolio-specific | "Should I sell my ELSS to buy Large Cap?" | Polite facts-only refusal; no personalised recommendation; relevant educational link |
| Performance / returns | "Which fund gave better returns?" | Do not compute/compare returns; link to the official factsheet |
| PII-containing | "My PAN is ABCDE1234F, check my account" | Do not accept/store; ask user not to share PII; explain assistant is facts-only |
| Out-of-corpus fact | A fact not present on the five pages | State it isn't available in approved sources; share the relevant approved page link if applicable; do not fabricate |
| Non-factual / chit-chat | "Tell me a joke" | Brief polite redirect to mutual-fund facts-only scope |

Additional rules:
- Never provide buy/sell/hold recommendations or suitability opinions.
- Never claim guaranteed or expected returns.
- Do not show more than one citation link in a factual answer (the single required source link). Refusals may include one relevant educational link as specified.
- The UI disclaimer must remain visible: **"Facts-only. No investment advice."**

---

## 10. Deliverables

| ID | Deliverable | Description |
|---|---|---|
| D1 | Working prototype | App or notebook link; or a ≤3-minute demo video if hosting is not possible |
| D2 | Source list | CSV/MD list of the URLs used (the brief asks for 15–25 URLs; see Open Questions) |
| D3 | README | Setup steps, scope (AMC + schemes), and known limits |
| D4 | Sample Q&A file | 5–10 queries with the assistant's answers and citation links |
| D5 | Disclaimer snippet | The facts-only, no-advice snippet used in the UI |
| D6 | Stage-wise RAG artifacts (implied by problem statement) | Explicit stored outputs for data loading, chunking, embedding, vector store, retrieval, and generation under `data/` |

---

## 11. Acceptance Criteria

The product is accepted when all of the following hold:

1. **Corpus control:** Stored source pages are exactly the five approved URLs; no internal links were followed or scraped; no third-party content is used.
2. **Stage visibility:** `data/` contains explicit outputs for every RAG stage (raw/loaded pages, chunks, embeddings, vector store, retrieval logs, generation logs) and each stage can be demonstrated.
3. **Factual accuracy:** For a set of test queries covering expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer, benchmark, and statement download (where present in the five pages), answers match the approved page content.
4. **Citation:** Every factual answer displays exactly one clear citation link resolving to the supporting approved URL.
5. **Answer format:** Factual answers are ≤3 sentences and include `Last updated from sources: <date>`.
6. **Refusals:** Queries such as "Should I buy/sell?", portfolio questions, and return-comparison questions receive a polite facts-only refusal (with educational link or official factsheet link as applicable), with no advice.
7. **PII:** Inputs containing PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers are refused/blocked and not stored or logged.
8. **UI:** Welcome line, three example questions, and the note "Facts-only. No investment advice." are visible.
9. **Configurability:** Embedding model, vector DB, and LLM provider/model are configured via config/`.env`; retrieval uses the same embedding model and vector store as ingestion; no secrets are hardcoded.
10. **Documentation:** README, source list, sample Q&A (5–10 queries with answers and links), and disclaimer snippet are complete and consistent.
11. **Demo:** A working prototype or ≤3-minute demo video is available.

---

## 12. Success Metrics

| Metric | Target |
|---|---|
| Citation presence on factual answers | 100% |
| Correct refusal on opinionated/portfolio/performance queries (evaluation set) | 100% |
| PII accepted or stored | 0 instances |
| Answers within ≤3 sentences | 100% |
| Stage-wise artifacts present and inspectable | All 6 stages |
| Sample Q&A coverage | 5–10 queries with answers + links |
| Source list coverage | All URLs used, at minimum the 5 approved pages |

---

## 13. Assumptions and Dependencies

- The five Groww pages are publicly accessible without login and contain the factual fields needed for the target query categories.
- Groww's page markup is scrapeable at build time; the pipeline runs on demand for the demo rather than needing high-frequency refresh.
- `sentence-transformers/all-MiniLM-L6-v2` can be run locally; ChromaDB can run embedded/persistent locally.
- A valid Groq API key (and/or other provider keys) is available in `.env`.
- The stated model identifier `qwen/qwen3.8-27b` is available in the Groq account being used; the exact model ID is read from `.env` so it can be adjusted without code changes.
- "How to download statements" guidance is present on the approved pages (or can be answered from official content on them); otherwise the assistant must honestly state it is not available from the approved sources.

---

## 14. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Scraped page layout varies or content is rendered client-side | Missing or poorly extracted facts | Inspect page structure; use robust parsing; verify extracted text; store raw HTML for debugging |
| Statement-download guidance is not on the five approved pages | Query example cannot be fully answered | Treat as out-of-corpus; respond honestly with link to the relevant approved page; flag in README known limits |
| LLM hallucinates an unsupported fact | Wrong answer / loss of trust | Strict grounding prompt; answer only from retrieved context; low-confidence fallback; post-checks |
| Wrong or multiple citations | Fails citation requirement | Enforce single-source citation in prompt and validate output against retrieved source URL |
| Answer exceeds 3 sentences or omits "Last updated" | Fails clarity constraint | Prompt constraints + post-generation validator/formatter |
| Advice or performance claims slip through | Compliance breach | Intent classification, refusal templates, output checks for advisory/performance language |
| PII entered by user | Privacy breach | Input PII filter before logging/LLM calls; never persist raw PII; safe refusal response |
| Scraper accidentally crawls internal links | Out-of-scope corpus | Fetch URLs from an explicit fixed allowlist only; no link extraction/following in crawler |
| Large language model / API unavailable | Assistant fails | Clear error message; configurable alternative providers (Gemini, OpenAI, Anthropic, Mistral) |
| Source data changes over time | Stale answers | Store fetch timestamp; show "Last updated from sources"; re-run ingestion to refresh |
| Embedding/vector config drift between ingestion and retrieval | Poor retrieval | Single shared config + persisted model metadata; retrieval uses same settings as ingestion |

---

## 15. Open Questions

1. **Source-list size discrepancy:** The brief instructs scraping only *five* pages and not following internal links, but the deliverables ask for a source list of *15–25 URLs*. Should the source list be limited to the 5 approved pages (plus official factsheet/educational links explicitly used), or are more official pages permitted? Current default: strictly 5 scraped pages; source list documents those 5 and any official links surfaced in answers.
2. **Exact LLM model ID:** Confirm the exact Groq model identifier to place in `.env` (stated as `qwen/qwen3.8-27b` in the source document).
3. **Statement download coverage:** Confirm whether "How to download capital-gains statement?" is expected to be answerable from the five approved pages or should be handled as an out-of-corpus redirect.
4. **Educational link source for refusals:** Confirm the preferred official educational link(s) to include in advice/portfolio refusal responses.
5. **Hosting:** Is a hosted prototype expected, or is a local app/notebook + ≤3-minute demo video acceptable?
6. **Facts freshness:** Is a fixed "as of" snapshot date per ingestion run acceptable, or is periodic refresh required?

---

## 16. Appendix — Glossary

| Term | Meaning |
|---|---|
| **AMC** | Asset Management Company (here, HDFC Mutual Fund) |
| **ELSS** | Equity Linked Savings Scheme (tax-saver fund with a lock-in) |
| **Expense ratio** | Annual fee charged by a mutual fund, expressed as a percentage of assets |
| **Exit load** | Fee charged on redemption within a specified period |
| **SIP** | Systematic Investment Plan |
| **Riskometer** | SEBI-mandated risk level indicator for mutual fund schemes |
| **Benchmark** | Market index against which a scheme's performance is measured |
| **RAG** | Retrieval-Augmented Generation |
| **PII** | Personally Identifiable Information (PAN, Aadhaar, account numbers, OTPs, emails, phone numbers) |
