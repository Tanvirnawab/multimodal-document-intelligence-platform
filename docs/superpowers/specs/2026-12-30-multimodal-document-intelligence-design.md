# Multimodal Document Intelligence Platform: Design

Date: 2026-12-30
Status: approved 2026-12-30 (licence: AGPL-3.0)

Items marked **[call]** are the builder's decisions, not the owner's. Any of them can be changed.

## 1. Intent

Build an application that answers questions about complex documents (annual reports, research papers, scans, DOCX files, images) using their text, tables, charts and images, and cites the page behind every answer.

It is a GitHub showcase of advanced AI/ML engineering. It therefore has to run for someone who clones it, be tested, and show measured evidence that the multimodal approach beats plain-text RAG.

### Goals

- Preserve document structure: pages, sections, table rows and columns, image references, bounding boxes.
- Answer chart questions from the actual chart image.
- Verify table arithmetic in code.
- Cite and visually highlight evidence at page level.
- Publish a reproducible comparison with a text-only baseline.

### Non-goals

- Multiple users, accounts or permissions.
- Public hosting. The deliverable is a Docker Compose deployment. A public demo would spend the owner's Gemini quota.
- Languages other than English. The chosen embedding model is English-only. **[call]**
- Editing documents, or training and fine-tuning models.

### Anti-goals

- Flattening documents to plain text.
- Reporting numbers that did not come from a real evaluation run.
- Guessing a chart's content from nearby text.
- Answering confidently when the evidence is missing.

## 2. Constraints

| Constraint | Consequence |
|---|---|
| 16 GB RAM, 2 GB GPU | All local models run on CPU. Long documents are processed in page batches. |
| C: has 16 GB free, D: has 36 GB | Virtual environment, model caches and data stay on D:. |
| Gemini free tier, unpublished daily limits for Flash models | No API calls during upload. Responses are cached. Evaluation is resumable. |
| Free-tier content is used to improve Google products | The README and upload screen warn against private documents. |
| Python 3.11.8 and Tesseract installed; LibreOffice not installed | See DOCX handling in section 5. |

## 3. Approaches

| Approach | Trade-off | Outcome |
|---|---|---|
| A. Gemini describes every visual at upload | Finds poorly captioned charts more reliably, but costs one call per visual and can exhaust the daily quota | Not chosen |
| **B. Index visuals locally; Gemini sees the crop at question time** | No API calls at upload and answers use the real chart, but charts without captions or readable labels can be missed | **Chosen by the owner** |
| C. Embed whole pages as images | Too heavy for this hardware and loses table structure | Ruled out |

## 4. Architecture

```
Upload -> validate -> job queue -> parse (Docling, Tesseract, PyMuPDF)
                                     |
                       typed elements + page images + crops
                          |                         |
                 SQLite (records, FTS5)     Qdrant (text + image vectors)
                          |                         |
Question -> analyse -> keyword + semantic + image search -> fuse -> rerank
                                                               |
                          evidence (text, table cells, chart crops)
                                                               |
                            Gemini structured answer -> verify -> cite
```

Streamlit talks only to FastAPI. FastAPI owns all storage.

### Components

| Directory | Responsibility |
|---|---|
| `app/` | Settings, shared data models, SQLite access, service wiring |
| `ingestion/` | Upload validation, type detection, background job |
| `parsers/` | Docling and PyMuPDF adapters that produce elements |
| `ocr/` | Scanned-page detection, Tesseract calls |
| `extraction/` | Table cells, figure crops, captions, section hierarchy |
| `multimodal/` | Gemini client, chart and diagram labelling |
| `embeddings/` | Text and image embedding models |
| `retrieval/` | Question analysis, search, fusion, reranking |
| `generation/` | Prompts, answers, calculation checks, citations, summaries, comparison |
| `evaluation/` | Dataset, document generator, baseline, metrics, runner |
| `api/`, `frontend/` | FastAPI routes; Streamlit interface |
| `tests/`, `configs/`, `docs/` | As named |

These are top-level Python packages, matching the requested structure.

### Technology

- **Parsing:** Docling for layout and tables; PyMuPDF for page rendering, crops and highlights.
- **OCR:** RapidOCR, which runs the PaddleOCR models on ONNX Runtime. This replaced Tesseract during phase 9: on scanned tuning tables cell F1 rose from 0.12-0.5 to 0.93-1.0, with equal accuracy on running text. **[call]**
- **Text embeddings:** `BAAI/bge-small-en-v1.5`. **[call]**
- **Image embeddings:** `clip-ViT-B-32` through Sentence Transformers. **[call]**
- **Reranker:** `BAAI/bge-reranker-base`. **[call]**
- **Vectors:** Qdrant. Embedded mode for local development, server mode in Docker.
- **Keyword search:** SQLite FTS5, which has BM25 ranking built in and needs no extra dependency. **[call]**
- **Model access:** LangChain chat models, used only for provider switching and structured output.
- **Answer model:** `gemini-3.8-flash`, fallback `gemini-3.5-flash-lite`. Image input is tested before anything depends on it.

All model names are settings.

## 5. Ingestion and parsing

1. **Validate.** Check the content signature rather than the extension. Enforce size and page limits. Reject encrypted or corrupt files with a clear message. Limit the uncompressed size of DOCX files. Store files under generated names.
2. **Deduplicate.** An upload with a known SHA-256 returns the existing document.
3. **Process in the background.** One worker thread inside the API process handles one document at a time and reports progress by page. Jobs interrupted by a restart are run again from the start.
4. **Detect scans per page.** A page with almost no embedded text goes to OCR, so mixed documents work.
5. **Parse in page batches.** The section path carries across batches.
6. **Store elements.**

Every element has: ID, document ID, type (`text`, `heading`, `table`, `chart`, `diagram`, `image`), page, bounding box when available, section path, caption, label such as "Table 12", reading order, and links to neighbouring elements.

- **Tables** also store a cell grid with row and column headers and spans, the printed unit ("in millions"), and a crop of the table.
- **Visuals** also store a crop, OCR text found inside it, and nearby text.
- **Chart or diagram:** uses Docling's picture classifier. A low-confidence result is stored as `image` and remains searchable.

**DOCX:** these files have no fixed pages. When LibreOffice is available (it is included in the Docker image), the file is converted to PDF and gets real page numbers. Without it, the document is parsed directly and citations name the section, and the interface says so. **[call]**

**Failures:** a page that fails is recorded and shown in the interface; the rest of the document continues. If every page fails, the document is marked failed.

## 6. Indexing

One Qdrant collection holds two named vectors, `text` and `image`. Payloads carry document ID, type, page, section and label for filtering.

- **Text** is chunked within a section and never across sections.
- **Tables** are indexed by caption, headers and rows. Large tables are split by rows with headers repeated, and every part points to the full table.
- **Visuals** have a text vector (caption, nearby text, OCR labels) and an image vector.
- **Page metadata** is held in SQLite.

Deleting a document removes its file, crops, records and vectors.

## 7. Retrieval

1. **Analyse the question** with rules: explicit references ("Table 12", "page 40"), and words that suggest charts, tables, comparison or calculation. No API call is used.
2. **Resolve follow-ups.** A question that depends on earlier turns is rewritten with one short Gemini call.
3. **Search** semantic, keyword and image indexes, with any document, page or type filters.
4. **Fuse** the results using reciprocal rank fusion.
5. **Rerank** the top candidates. Visuals are reranked on their text; strong image matches keep a reserved place, because the reranker cannot see images.
6. **Select evidence.** An explicit reference is always included. In multi-document questions, each document gets its own share.

Every type is always searched. The analysis changes only how many places each type gets, so a wrong guess does not hide the evidence.

## 8. Answering

Gemini receives numbered evidence: text, tables with row and column identifiers, and the actual crops for visuals. It returns structured output: the answer, evidence IDs, calculations, and whether the evidence was sufficient.

**Calculations.** The model names the operation (sum, difference, ratio, percentage change, average) and the table cells to use, and leaves a placeholder in the answer. Python reads those cells, handles units, separators and parenthesised negatives, computes with decimals and fills in the placeholder. If a cell cannot be resolved, the answer says the calculation is unverified.

**Values read from charts** are marked approximate unless the value is printed on the chart.

**Citations** must refer to evidence that was actually supplied. Invalid ones are removed and lower the confidence.

**Confidence** is High, Medium or Low with reasons, based on reranker score, valid citations, verified calculations, and whether each number in the answer appears in the evidence. It is a heuristic and is not presented as a probability.

**Insufficient evidence** produces a statement of what was not found.

### Other features

- **Summary:** one call when the document fits the configured token limit, otherwise parts are summarised and merged. Results are stored.
- **Financial analysis:** finds the main statements, extracts key figures and computes growth and margins through the calculation path above.
- **Cross-document comparison:** balanced retrieval, with citations per document.
- **Conversation memory:** chats are stored in SQLite. "Which page has the evidence?" is answered from the stored citations.

### API failures

Rate-limit and temporary errors are retried with increasing delays, then the fallback model is tried. If the daily quota is exhausted, the interface says so and still shows the retrieved evidence.

## 9. Interface

```
+--------------+-----------------------------+---------------------------+
| Library      | Chat                        | Source viewer             |
| + Upload     | Q: What was total revenue?  | < page 42 of 200 >        |
| report.pdf   | A: $4.2 billion [1]         | +-----------------------+ |
|   ready      |    Confidence: High         | |  page image with      | |
| scan.pdf     |    [1] Table 12, page 42    | |  highlighted evidence | |
|   60 of 180  |                             | +-----------------------+ |
| Chats        | Ask a question...           | Page | Tables | Figures   |
+--------------+-----------------------------+---------------------------+
```

Selecting a citation opens its page with the evidence highlighted. The Tables tab shows extracted rows and columns beside the original crop. Summary, financial analysis and comparison are actions on selected documents.

## 10. Security

- Document text is treated as data in prompts, and the model has no tools, so instructions hidden in a document cannot trigger actions.
- The API key lives in `.env`, which Git ignores, and is never logged or returned.
- Services bind to localhost by default. An optional access key protects the API when it is exposed.
- Page and crop files are served by ID, never by a path supplied by the client.

## 11. Evaluation

### Dataset

At least 100 questions: 30 text, 30 table, 30 chart or image, 10 cross-document.

- About 80 use generated documents with exactly known answers, including degraded scans.
- At least 20 use real public reports, with each answer checked against its source page. Downloads are scripted and the files are not redistributed.
- About 20 further questions form a separate tuning set. Settings are never tuned on the 100 test questions.

Generated documents are easier than real ones, so results are reported separately for each group.

### Metrics

| Area | Measure |
|---|---|
| OCR | Character and word error rate |
| Tables | Cell-level precision, recall and F1 |
| Retrieval | Recall@K, Precision@K, MRR, by gold page |
| Answers | Numeric tolerance or accepted-answer match; Gemini judge only for free-text answers |
| Faithfulness | Number grounding plus Gemini judge |
| Citations | Share of cited pages that are gold pages, and share of gold pages cited |
| Latency | Median and 95th percentile per stage, uncached calls only |

The judge is from the same model family as the answerer, which can bias it. The report states this.

### Baseline

Plain text in fixed-size chunks, semantic search only, same embedding model and same Gemini model. Scanned pages are given OCR text so the baseline is not unfairly weakened. Retrieval-only variants show what keyword search and reranking contribute, without using API calls.

### Quota and cost

A full run needs at most about 400 calls: 200 answers and up to 200 judgements. Results are saved after each question, so a run can continue the next day. On the paid tier, assuming about 6,000 input and 800 output tokens per call at the January 2027 price of `gemini-3.8-flash` ($1.50 and $7.50 per million), a run would cost roughly $6.

### Success

The multimodal system beats the baseline on table and chart questions, without being worse on text questions. If it does not, the README reports that.

## 12. Testing

- Unit tests for number parsing, calculations, fusion, chunking, citation checks, validation and metrics.
- Integration tests with small generated files, embedded Qdrant and a fake chat model, so the suite needs no key.
- API tests, and Streamlit tests using its built-in test tool.
- Tests marked `live` call Gemini and run only on request.

A phase is complete only when its tests pass.

## 13. Phases

| Phase | Result | Exit check |
|---|---|---|
| 1. Setup | Packages, settings, storage, health endpoint | Tests run in Python 3.11; Gemini image input confirmed once a key exists |
| 2. Ingestion | Upload, validation, jobs, library | Good and bad files behave correctly |
| 3. OCR and layout | Elements with pages, sections, boxes | A mixed scanned and digital PDF parses correctly |
| 4. Tables and charts | Cell grids, crops, captions, labels | Known tables match cell by cell |
| 5. Indexing | Text and image vectors, keyword index | Deleting a document leaves nothing behind |
| 6. Retrieval | Hybrid search and reranking | Known questions find their gold pages |
| 7. Answers | All section 8 features | Calculation, citation and quota paths tested |
| 8. Interface | Full Streamlit application | Upload-to-highlight flow works in a browser |
| 9. Evaluation | Dataset, baseline, report | Published figures come from saved runs |
| 10. Deployment | Docker Compose, final documentation | A clean start answers a question |

Each phase ends with a short architecture and dependency explanation and updated documentation.

## 14. Needed from the owner

- A Gemini key placed in `.env` before live checks in phase 7. It should not be pasted into chat.
- Docker Desktop running for phase 10. Its storage is probably on C:, where the image may not fit, so it may need moving to D: first.
- A licence decision before publishing. PyMuPDF is AGPL-licensed (or commercial). The simplest route is to publish this repository under AGPL-3.0. A permissive licence such as MIT would call for replacing PyMuPDF with `pypdfium2`.

## 15. Left to the builder

Chunk sizes, search depths, confidence thresholds, table schemas, endpoint names, visual styling, and which public reports to use.
