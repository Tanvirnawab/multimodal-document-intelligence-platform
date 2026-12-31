# Multimodal Document Intelligence Platform

Ask questions about annual reports, research papers, scans and DOCX files, and get answers from their text, tables and charts, with the page that proves each claim highlighted.

- **Charts are read from the chart.** The model receives the actual image at question time, not a description or the surrounding text.
- **Arithmetic is not left to the model.** It names the table cells and the operation. Python reads the stored cells and computes the result, or says that it could not.
- **Citations are checked.** A citation must point to evidence that was retrieved, and opens the page with that evidence highlighted.
- **Confidence comes with reasons.** High, Medium or Low, based on checks you can read. It is a heuristic, not a probability.

![The app answers "How many orders did Northwind Optics receive in Q3 2025?" with 212 and highlights the bar chart on page 5 that shows it](docs/images/chart-answer.png)

*A value read from a chart. The cited chart is highlighted on its page.*

![The app answers "What was Castellan Rail's operating margin in 2025?" with 12.5%, shows the calculation 342 of 2,736, and highlights the income statement on page 3](docs/images/table-answer.png)

*A margin computed from the table cells of a scanned page. Both reports are generated samples.*

## Results

100 questions (30 text, 30 table, 30 chart, 10 cross-document), answered by the platform and by a text-only RAG baseline with the same embedding model and the same answer model, `gemini-3.5-flash-lite`:

| | Baseline | Platform |
|---|---|---|
| Correct answers | 77% | **99%** |
| - text | 100% | 100% |
| - tables | 90% | 97% |
| - charts | 37% | **100%** |
| - cross-document | 90% | 100% |
| Faithful to the evidence | 86% | 98% |
| Citation precision / recall | 0.82 / 0.82 | 0.98 / 0.99 |
| Recall@8 / MRR | 0.96 / 0.53 | 0.99 / 0.93 |
| Median time per answer, search + model | 0.1 + 2.2 s | 3.3 + 6.0 s |

How to read this:

- **The gain comes from charts.** On plain text the baseline is as good, on tables it is close, and it is faster.
- **The reports are mostly generated.** 80 questions use four generated company reports with known answers. The other 20 use two US Census Bureau reports; there the platform scored 95% and the baseline 80%.
- **This is the second full run, so read 99% as optimistic.** The first run scored 94% against 74%. Three of the platform's six mistakes were operating margins shown as 0.16 instead of 16%; that was fixed and checked on a separate tuning report, then all questions were asked again. Model replies also vary between runs.
- **Times come from one busy laptop.** The platform's median search time was 6.7 s in the first run and 3.3 s in the second.
- **OCR was measured on only two clean generated scans** (no character errors), so expect worse on real scans. Extracted tables matched all cells in the 12 generated tables.
- **Faithfulness is judged by the same model that writes the answers,** which can bias it. Correctness is scored in code.

Every figure is in [evaluation/results/report.md](evaluation/results/report.md), and every answer is next to it.

## Quick start

You need Docker and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
cp .env.example .env    # then set GOOGLE_API_KEY
docker compose up --build
```

Open http://localhost:8501. The first document takes longer because the local models are downloaded once. If a port is taken, set `UI_PORT` or `API_PORT` in `.env`.

> **Privacy:** on Gemini's free tier, Google may use submitted content to improve its products. Use a paid key for private documents. Parsing, search and OCR always run on your machine; questions and the evidence for them are sent to Gemini.

### Without Docker

Requires Python 3.11. LibreOffice is optional and gives DOCX files real page numbers.

```bash
python -m venv .venv
.venv/Scripts/activate          # Linux and macOS: source .venv/bin/activate
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
uvicorn api.main:create_app --factory
streamlit run frontend/ui.py    # in a second terminal
```

## How it works

```
Upload -> validate -> Docling + RapidOCR -> typed elements (text, table, chart, diagram, image)
                                                 |                         |
                                      SQLite + keyword index      Qdrant text and image vectors
                                                 |                         |
Question -> analyse -> keyword + semantic + image search -> rank fusion -> BGE reranker
                                                                               |
                         text, table cells with coordinates, chart images -> Gemini
                                                                               |
                          check citations, compute from cells, check numbers -> answer
```

More detail is in [docs/architecture.md](docs/architecture.md).

## Configuration

Defaults for models and limits are in [configs/default.env](configs/default.env). Override them in `.env` or with environment variables; every option is listed in [app/settings.py](app/settings.py). `LLM_PROVIDER` accepts any provider supported by LangChain's `init_chat_model`. Install that provider's package and set its own API key variable.

The API has no user accounts. It binds to localhost. Set `API_ACCESS_KEY` before exposing it to a network.

## Tests

```bash
pytest               # no key, network or model files needed
pytest -m models     # real parsing and embedding models
pytest -m live       # calls Gemini
```

## Evaluation

```bash
python -m evaluation.make_docs        # reports with known answers
python -m evaluation.run extraction   # OCR and table accuracy
python -m evaluation.run retrieval    # recall, precision, MRR; no API calls
python -m evaluation.run answers      # both systems; run again to continue after a quota limit
python -m evaluation.run report
```

## Limitations

- English only.
- One document is processed at a time, on the CPU. Long reports take a while.
- DOCX files are read through their PDF version. A very small table without borders can be read as plain text.
- A calculation is refused, not guessed, when a table cell holds words as well as a number.
- Small chart labels are sometimes misread by OCR. This can affect search, but not answers, which use the image.
- A chart with no caption and no readable labels can be missed by search.
- Values read from a chart without printed numbers are estimates and are marked as such.
- Tables that continue across pages are stored as one table per page.

## Licence

[AGPL-3.0](LICENSE), because PyMuPDF is licensed under it.
