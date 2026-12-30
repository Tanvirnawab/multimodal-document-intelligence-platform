# Multimodal Document Intelligence Platform

Ask questions about annual reports, research papers, scans and DOCX files, and get answers from their text, tables and charts, with the page that proves each claim highlighted.

- **Charts are read from the chart.** The model receives the actual image at question time, not a description or the surrounding text.
- **Arithmetic is not left to the model.** It names the table cells and the operation. Python reads the stored cells and computes the result, or says that it could not.
- **Citations are checked.** A citation must point to evidence that was retrieved, and opens the page with that evidence highlighted.
- **Confidence comes with reasons.** High, Medium or Low, based on checks you can read. It is a heuristic, not a probability.

## Results

See [evaluation/results/report.md](evaluation/results/report.md) once an evaluation has been run. It compares the platform with a text-only baseline that uses the same embedding model and the same answer model. No figures are quoted here until they come from a saved run.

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
- A chart with no caption and no readable labels can be missed by search.
- Values read from a chart without printed numbers are estimates and are marked as such.
- Tables that continue across pages are stored as one table per page.

## Licence

[AGPL-3.0](LICENSE), because PyMuPDF is licensed under it.
