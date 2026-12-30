# Architecture

## Data model

Every document becomes a list of elements in reading order. An element has a type (`text`, `heading`, `table`, `chart`, `diagram`, `image`), page, bounding box, section path, caption and label. Tables also keep their cells with row, column, spans and header flags, and the unit the table declares. Visuals keep a cropped image and the text found inside it.

Boxes are in PDF points on the page as displayed, measured from the top left. This makes highlights correct on rotated and cropped pages.

| Store | Holds |
|---|---|
| SQLite | Documents, elements, keyword index (FTS5), chats, stored summaries |
| Qdrant | One point per chunk, with a text vector and, for visuals, an image vector |
| Files | The original, the PDF used for viewing, and crops |

Every chunk starts with the document title, because similar reports contain nearly identical tables. A chunk never crosses a section or page, so each citation has one page. Parts of a long table share a key and count as one search result.

## Processing

`ingestion/worker.py` runs one document at a time in a background thread. `Services.process` clears earlier content first, so a job interrupted by a restart can simply run again. When a document is deleted while it is processed, everything written afterwards is removed too.

Pages are parsed in batches of 10. If a batch fails, its pages are tried one by one, and a page that still fails is reported without losing the others. Each page is checked for embedded text, so documents that mix digital and scanned pages work.

## Retrieval

`retrieval/query.py` reads the question with rules: named tables and figures, page numbers, and words that suggest a chart, table or comparison. This only changes emphasis. Every type is always searched, so a wrong guess does not hide the evidence.

Keyword, semantic and image results are combined with reciprocal rank fusion, then reranked. Named items and strong image matches keep a reserved place, because the reranker reads text and cannot judge an image. When several documents are selected, each gets an equal share.

## Answers

Gemini returns structured output: answer, evidence numbers, calculations, and whether the evidence was sufficient. `generation/answer.py` then checks it:

1. Citations to evidence that was not supplied are removed.
2. Calculations are computed in `generation/calc.py` from the stored cells. Blank, dashed or footnoted cells are never guessed; the answer says that the calculation is unverified.
3. Every other number is looked up in the cited evidence, allowing for rounding and scale.
4. The outcome of these checks sets the confidence level and its reasons.

Document text is untrusted. The prompt says so, and the model has no tools, so instructions hidden in a document cannot trigger an action. They could still influence the wording of an answer.

## Dependencies

| Package | Used for |
|---|---|
| Docling | Layout, reading order, table structure, picture classification |
| PyMuPDF | Page images, crops, scan detection |
| RapidOCR | PaddleOCR models on ONNX Runtime, for scanned pages and text inside visuals |
| Sentence Transformers | BGE text embeddings, CLIP image embeddings, BGE reranker |
| Qdrant | Vector search with filters |
| LangChain | Model access and provider switching only |
| FastAPI, Streamlit | API and interface |
