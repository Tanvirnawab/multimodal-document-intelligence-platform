# Multimodal Document Intelligence Platform Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Answer questions about complex documents from their text, tables, charts and images, with verified arithmetic and page-level citations.

**Architecture:** FastAPI owns SQLite (records, FTS5), Qdrant (text and image vectors) and files; a single worker thread parses uploads. Retrieval fuses keyword, semantic and image search, then reranks. Gemini sees real chart crops at question time and returns structured output that Python verifies. Streamlit is a pure API client.

**Tech Stack:** Python 3.11, FastAPI, Streamlit, Docling, PyMuPDF, Tesseract, Qdrant, Sentence Transformers, LangChain with Gemini, pytest, Docker.

**Spec:** `docs/superpowers/specs/2026-12-30-multimodal-document-intelligence-design.md`

## Global Constraints

- Python 3.11. Environment, model caches and data stay on D:, inside the project folder.
- No Gemini calls during upload or indexing.
- The default test suite needs no API key and no network. Tests that load real models are marked `models`; tests that call Gemini are marked `live`.
- Models: `BAAI/bge-small-en-v1.5`, `clip-ViT-B-32`, `BAAI/bge-reranker-base`, `gemini-3.8-flash`, fallback `gemini-3.5-flash-lite`. All are settings.
- Bounding boxes are `(x0, y0, x1, y1)` in PDF points with a top-left origin. Pages count from 1.
- The frontend imports no backend package. Its entry file is `frontend/ui.py`, because `frontend/app.py` would shadow the `app` package.
- Licence: AGPL-3.0. Published figures come only from saved evaluation runs.
- Run tests with `.venv/Scripts/python -m pytest`. Commit after each task.

## Review Focus

1. A rotated or cropped PDF page: highlights still land on the evidence (Task 4).
2. Deleting a document while it is processing: no records or vectors reappear (Task 6).
3. A table with blank, dash or footnoted cells: the calculation is marked unverified, never treated as zero (Task 8).
4. Punctuation or FTS5 operators in a question (`"`, `*`, `AND`, `C++`): search works and does not raise an error (Task 7).
5. Non-ASCII file names and two files with the same name: both upload and display correctly (Task 2).

## File Map

| File | Responsibility |
|---|---|
| `app/settings.py` | `Settings` from environment and `.env` |
| `app/models.py` | Shared Pydantic models |
| `app/store.py` | All SQLite access |
| `app/services.py` | Builds and holds the service objects |
| `ingestion/validate.py`, `ingestion/worker.py` | Upload checks; background job |
| `parsers/document.py`, `parsers/pages.py` | Docling to elements; PyMuPDF rendering, crops, highlights |
| `ocr/tesseract.py` | Scan detection and image OCR |
| `extraction/tables.py`, `extraction/structure.py` | Cell grids, units, row text; labels and sections |
| `embeddings/models.py` | Text and image encoders |
| `retrieval/index.py`, `retrieval/query.py`, `retrieval/search.py` | Qdrant; question analysis; fused search and reranking |
| `multimodal/llm.py` | Gemini access, retry, fallback, cache |
| `generation/calc.py`, `generation/answer.py`, `generation/reports.py` | Arithmetic; answers; summary and financial analysis |
| `evaluation/make_docs.py`, `metrics.py`, `baseline.py`, `run.py` | Dataset, metrics, baseline, runner |
| `api/main.py`, `frontend/ui.py` | Routes; interface |

---

## Phase 1: Setup

### Task 1: Settings, models, storage, health

**Files:** Create `app/settings.py`, `app/models.py`, `app/store.py`, `api/main.py`, `.env.example`, `pytest.ini`, `LICENSE`, `README.md`; Test `tests/test_store.py`, `tests/test_api.py`

**Produces:**
- `Settings` with `data_dir`, `qdrant_url`, `google_api_key`, model names, `max_upload_mb=100`, `max_pages=500`, `api_access_key`
- `Cell(row, col, text, row_span=1, col_span=1, header=False)`; `Table(n_rows, n_cols, cells, unit="")`
- `Element(id, doc_id, type, page, bbox, section, caption, label, order, text, nearby_text, table, crop)`; `type` is `text|heading|table|chart|diagram|image`
- `Document(id, name, sha256, kind, status, pages, pages_done, error, page_errors, paginated)`; `status` is `queued|processing|ready|failed`
- `Store(path)` with `add_document`, `get_document`, `find_sha`, `list_documents`, `update_document(id, **fields)`, `delete_document`, `save_elements`, `get_element`, `elements(doc_id, type=None, page=None)`, `find_label(label, doc_ids)`, `add_chat`, `list_chats`, `add_message`, `messages(chat_id)`
- `create_app(settings=None, services=None) -> FastAPI`

- [ ] Write failing tests: element round-trip preserves table spans and bbox; deleting a document removes its elements; `GET /health` returns `{"status": "ok"}`; with `api_access_key` set, a request without the `X-API-Key` header gets 401.
- [ ] Run and see them fail. Implement. SQLite uses WAL, foreign keys with cascade, and one connection per call so threads are safe.
- [ ] Run and see them pass. Commit `feat: add settings, storage and API skeleton`.

## Phase 2: Ingestion

### Task 2: Upload, validation, job worker, library

**Files:** Create `ingestion/validate.py`, `ingestion/worker.py`; Modify `api/main.py`; Test `tests/test_ingestion.py`

**Produces:**
- `validate(data: bytes, settings) -> tuple[str, int | None]` returning kind (`pdf|docx|image`) and page count; raises `InvalidUpload(message)`
- `Worker(store, process: Callable[[str], None])` with `start()`, `submit(doc_id)`, `stop()`
- Routes: `POST /documents`, `GET /documents`, `GET /documents/{id}`, `DELETE /documents/{id}`

- [ ] Write failing tests: a PDF named `.txt` is accepted as PDF; text named `.pdf`, an encrypted PDF, a truncated PDF, an oversized file, and a DOCX over the uncompressed limit each get 4xx with a clear message; the same bytes twice return the same ID; two different files with the same non-ASCII name both list correctly; a job left in `processing` runs again on `start()`; an exception in `process` gives `failed` with the error.
- [ ] Run, implement, run. Commit `feat: add document upload and background processing`.

## Phase 3: OCR and layout

### Task 3: Docling parsing with per-page OCR

**Files:** Create `ocr/tesseract.py`, `extraction/structure.py`, `parsers/document.py`; Test `tests/test_parsing.py`, `tests/conftest.py`

**Produces:**
- `needs_ocr(page: fitz.Page) -> bool`: fewer than 30 text characters
- `ocr_image(path) -> str`
- `parse_label(caption) -> str`: `"Table 12: Revenue"` gives `"table 12"`; `"Fig. 3a"` gives `"figure 3a"`
- `SectionTracker` with `heading(text, level)` and `path -> list[str]`
- `DocumentParser(settings).parse(doc, source, crops_dir, on_page) -> list[Element]`, in batches of 10 pages, with a failed batch retried page by page and errors recorded

- [ ] Write failing unit tests for labels, section nesting and scan detection.
- [ ] Write a failing `models` test: a generated PDF with one digital and one scanned page yields text from both, correct pages, section paths and top-left boxes.
- [ ] Run, implement, run. Commit `feat: parse layout with per-page OCR`.

### Task 4: Page images and highlights

**Files:** Create `parsers/pages.py`; Modify `api/main.py`; Test `tests/test_pages.py`

**Produces:** `render_page(path, page, boxes=(), dpi=110) -> bytes`; `crop(path, page, bbox, out, dpi=200)`; `docx_to_pdf(path) -> Path | None`; route `GET /documents/{id}/pages/{n}/image?highlight=<element_id>`

- [ ] Write failing tests: a highlight changes pixels inside the box and not outside it, for normal, 90-degree rotated and cropped pages; an unknown page gives 404; `docx_to_pdf` returns `None` when LibreOffice is absent.
- [ ] Run, implement, run. Commit `feat: render pages with evidence highlights`.

## Phase 4: Tables and charts

### Task 5: Table grids, visuals, captions

**Files:** Create `extraction/tables.py`; Modify `parsers/document.py`, `api/main.py`; Test `tests/test_tables.py`

**Produces:**
- `from_docling(table_data, caption, nearby) -> Table`; `find_unit(text) -> str` (`thousand|million|billion|""`)
- `to_text(table, rows=None) -> str` with `r3 | Revenue | c1=4,200` style identifiers for prompts; `chunks(table, max_rows=20) -> list[str]` with repeated headers
- Routes: `GET /documents/{id}/elements?type=&page=`, `GET /elements/{id}/crop`

- [ ] Write failing tests: spans and headers survive; units are found in captions and nearby text; a 45-row table gives 3 chunks, each with headers. `models` test: a generated ruled table matches cell by cell, and a bar chart is stored with a crop, caption, and OCR text.
- [ ] Run, implement, run. Commit `feat: extract tables and visuals`.

## Phase 5: Indexing

### Task 6: Embeddings and connected indexes

**Files:** Create `embeddings/models.py`, `retrieval/index.py`, `app/services.py`; Modify `app/store.py`, `ingestion/worker.py`; Test `tests/test_index.py`

**Produces:**
- `Encoder` protocol: `text(list[str]) -> list[list[float]]`, `query(str)`, `image(list[Path])`, `image_query(str)`; `LocalEncoder` loads models on first use
- `Chunk(id, element_id, doc_id, type, page, text)`; `make_chunks(elements) -> list[Chunk]`: text up to 1,200 characters within one section
- `VectorIndex(client, encoder)` with `add`, `search_text`, `search_image`, `delete(doc_id)`
- `Store.add_chunks`, `Store.keyword_search(query, limit, filters)`

- [ ] Write failing tests with a deterministic fake encoder: chunks never cross sections; filters by document, page and type work; delete leaves zero rows and points; a document deleted during processing leaves nothing behind.
- [ ] Run, implement, run. Commit `feat: index text, tables and visuals`.

## Phase 6: Retrieval

### Task 7: Question analysis, hybrid search, reranking

**Files:** Create `retrieval/query.py`, `retrieval/search.py`; Test `tests/test_retrieval.py`

**Produces:**
- `analyse(question) -> Query(text, labels, pages, wants: set[str])`
- `rrf(rankings: list[list[str]], k=60) -> list[tuple[str, float]]`
- `Retriever(store, index, reranker).search(question, doc_ids=None, types=None, pages=None, k=8) -> list[Hit]`; `Hit(element, score, rerank_score, sources)`

- [ ] Write failing tests: "Table 12" always includes that table; `rrf` matches a hand-computed result; FTS5 operators and punctuation do not raise; a strong image match survives a poor reranker score; with two documents, both are represented.
- [ ] Run, implement, run. Commit `feat: add hybrid retrieval with reranking`.

## Phase 7: Answers

### Task 8: Verified calculations

**Files:** Create `generation/calc.py`; Test `tests/test_calc.py`

**Produces:** `parse_number(text) -> Decimal | None`; `Calculation(id, operation, operands: list[CellRef])`; `CellRef(evidence, row, col)`; `compute(calculation, tables) -> CalcResult(value, display, verified, reason)`. Operations: `sum`, `difference` (first minus second), `ratio`, `percent_change` (old, then new), `average`.

- [ ] Write failing tests: `(1,234)` is -1234; `$4.2` is 4.2; `12.5%` is 12.5; blank, `-`, `n/a` and header cells give unverified results; a footnote such as `4,200(1)` is unverified; division by zero is unverified; mixed units are converted; percentage change from a negative base is unverified.
- [ ] Run, implement, run. Commit `feat: verify calculations from table cells`.

### Task 9: Gemini client and cited answers

**Files:** Create `multimodal/llm.py`, `generation/answer.py`; Modify `api/main.py`; Test `tests/test_answer.py`, `tests/test_live.py`

**Produces:**
- `LLM(settings, model=None).structured(prompt, schema, images=()) -> BaseModel`; retry, fallback, disk cache; raises `QuotaExhausted` or `ModelUnavailable`
- `Answerer(...).ask(question, chat_id, doc_ids, filters) -> Answer(text, citations, calculations, confidence, reasons, sufficient, evidence)`
- `POST /ask`, `GET /chats`, `GET /chats/{id}`

- [ ] Write failing tests with a fake model: chart evidence sends the crop file itself; invented evidence IDs are removed and lower confidence; `{calc1}` is replaced by Python's value; a number absent from evidence lowers confidence; a follow-up triggers one rewrite and a first question triggers none; quota exhaustion returns the evidence with a clear message. `live` test: Gemini reads a printed value from a generated chart.
- [ ] Run, implement, run. Commit `feat: answer with verified citations`.

### Task 10: Summary, financial analysis, comparison

**Files:** Create `generation/reports.py`; Modify `api/main.py`; Test `tests/test_reports.py`

**Produces:** `summarise(doc_id)`, `analyse_financials(doc_id)`, `compare(question, doc_ids)`; routes `POST /documents/{id}/summary`, `POST /documents/{id}/financials`, `POST /compare`

- [ ] Write failing tests: a long document is split and merged; a second summary makes no call; growth figures come from `compute`; comparison cites every document, or states which one lacks evidence.
- [ ] Run, implement, run. Commit `feat: add summary, financial analysis and comparison`.

## Phase 8: Interface

### Task 11: Streamlit application

**Files:** Create `frontend/ui.py`, `.streamlit/config.toml`; Test `tests/test_ui.py`

- [ ] Write failing `AppTest` tests against a stub API: the library shows progress and errors; selecting a citation opens its page with the highlight parameter; the Tables tab shows rows and columns; chat history reloads; an unreachable API shows a message, not a traceback; the upload panel shows the privacy warning.
- [ ] Run, implement, run. Check upload-to-highlight in a real browser. Commit `feat: add document workspace interface`.

## Phase 9: Evaluation

### Task 12: Dataset, metrics, baseline, runner

**Files:** Create `evaluation/make_docs.py`, `evaluation/metrics.py`, `evaluation/baseline.py`, `evaluation/run.py`, `evaluation/dataset/test.jsonl`, `evaluation/dataset/tuning.jsonl`, `evaluation/real_docs.json`; Test `tests/test_evaluation.py`

**Produces:** question records `{id, category, source, question, docs, gold_pages, answer, answer_type, tolerance}`; metrics `cer`, `wer`, `cell_prf`, `recall_at_k`, `precision_at_k`, `mrr`, `answer_correct`, `citation_scores`; command `python -m evaluation.run --system multimodal|baseline [--retrieval-only]`

- [ ] Write failing tests: each metric matches a hand-computed case; the dataset has at least 30/30/30/10 with at least 20 real questions and unique IDs; generation is deterministic; an interrupted run resumes without repeating questions.
- [ ] Run, implement, run. Check every real-report answer against its rendered page.
- [ ] Run extraction and retrieval evaluation, tune on the tuning set only, then run both systems with Gemini. Save results in `evaluation/results/`. Commit `feat: evaluate against text-only baseline`.

## Phase 10: Deployment

### Task 13: Docker and final documentation

**Files:** Create `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `docs/architecture.md`; Modify `README.md`

- [ ] One image with Tesseract and LibreOffice serves both the API and the interface; Qdrant is separate; ports bind to `127.0.0.1`; data and model caches are volumes; the container user is not root.
- [ ] Run `docker compose up --build`, upload a PDF and a DOCX, ask a question, restart, and confirm that data persists.
- [ ] Complete the README with architecture, setup, measured results, limitations and licence. Commit `feat: add container deployment`.
