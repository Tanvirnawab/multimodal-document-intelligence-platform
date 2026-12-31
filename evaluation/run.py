"""Evaluate the platform against the text-only baseline.

python -m evaluation.run extraction            OCR and table accuracy
python -m evaluation.run retrieval             Recall, precision and MRR for each variant; no API calls
python -m evaluation.run answers               Both systems with the real model; continues where it stopped
python -m evaluation.run report                Write results/report.md from the saved results
Add --split tuning to use the tuning set.
"""
import argparse
import json
import time
from pathlib import Path

from pydantic import BaseModel

from app.models import Document
from app.services import Services
from app.settings import ROOT, Settings
from evaluation import metrics
from evaluation.baseline import Baseline
from extraction.tables import grid
from multimodal.llm import LLM, ModelUnavailable
from retrieval.search import Retriever

RESULTS = Path(__file__).parent / "results"
DATA = ROOT / "data" / "eval"
K = 8

JUDGE = """Decide whether every factual claim in the answer is supported by the evidence. Attached images are evidence too.
Correct arithmetic on supported numbers counts as supported. A statement that information is missing counts as supported
when the evidence indeed lacks it. First write your working: quote the evidence for each claim, and redo any calculation
step by step. Rounding is fine. Then decide.

Question: {question}
Answer: {answer}

Evidence:
{evidence}
"""


class Verdict(BaseModel):
    working: str
    supported: bool
    unsupported_claims: list[str] = []


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def save(name: str, data) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def eval_settings() -> Settings:
    # No fallback model: mixing models would make the comparison meaningless.
    return Settings(data_dir=DATA / "platform", llm_cache=True, llm_fallback_model="", qdrant_url="")


def ingest(services: Services, documents: dict[str, Path]) -> None:
    """Process documents that are not ready yet. IDs are file names, as used by the dataset."""
    for doc_id, path in documents.items():
        doc = services.store.get_document(doc_id)
        if doc and doc.status == "ready":
            continue
        if doc is None:
            folder = services.folder(doc_id)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "source").write_bytes(path.read_bytes())
            services.store.add_document(Document(id=doc_id, name=path.name, sha256=doc_id, kind="pdf"))
        started = time.perf_counter()
        services.process(doc_id)
        services.store.update_document(doc_id, status="ready")
        print(f"processed {doc_id} in {time.perf_counter() - started:.0f} s", flush=True)


def extraction(services: Services, truth: dict) -> dict:
    ocr, scores = [], []
    for doc_id, known in truth.items():
        elements = services.store.elements(doc_id)
        if known["scanned"]:
            for page, text in known["text"].items():
                output = " ".join(e.text for e in elements if e.page == int(page) and e.type in ("text", "heading"))
                if any(t["page"] == int(page) for t in known["tables"]) or int(page) > 3:
                    continue  # tables and charts are scored separately; only running text is compared here
                ocr.append((metrics.cer(text, output), metrics.wer(text, output)))
        for table in known["tables"]:
            found = [grid(e.table) for e in elements if e.type == "table" and e.page == table["page"]]
            best = max((metrics.cell_prf(table["rows"], rows) for rows in found), key=lambda s: s[2], default=(0, 0, 0))
            scores.append(best)
    average = lambda values: sum(values) / len(values) if values else None  # noqa: E731
    return {"ocr_pages": len(ocr), "cer": average([c for c, _ in ocr]), "wer": average([w for _, w in ocr]),
            "tables": len(scores), "cell_precision": average([s[0] for s in scores]),
            "cell_recall": average([s[1] for s in scores]), "cell_f1": average([s[2] for s in scores])}


def searchers(services: Services, baseline: Baseline) -> dict:
    """Name to function giving ranked (document, page) pairs."""
    def platform(retriever):
        return lambda q, docs: [(h.chunk.doc_id, h.chunk.page) for h in retriever.search(q, docs, k=K)]

    return {
        "baseline": lambda q, docs: [(c.doc_id, c.page) for c in baseline.search(q, docs, K)],
        "multimodal without reranker": platform(Retriever(services.store, services.index)),
        "multimodal": platform(services.retriever),
    }


def selected_docs(question: dict) -> list[str] | None:
    """Comparisons run on selected documents, as in the interface. Other questions search the whole library."""
    return question["docs"] if question["category"] == "cross" else None


def retrieval(questions: list[dict], systems: dict) -> dict:
    result = {}
    for name, search in systems.items():
        rows = []
        for question in questions:
            gold, groups = set(question["gold_pages"]), metrics.gold_groups(question)
            started = time.perf_counter()
            pages = list(dict.fromkeys(f"{doc}:{page}" for doc, page in search(question["question"], selected_docs(question))))
            rows.append({"category": question["category"], "seconds": time.perf_counter() - started,
                         "recall@1": metrics.recall_at_k(groups, pages, 1), "recall@3": metrics.recall_at_k(groups, pages, 3),
                         f"recall@{K}": metrics.recall_at_k(groups, pages, K),
                         "precision@3": metrics.precision_at_k(gold, pages, 3), "mrr": metrics.mrr(gold, pages)})
        fields = [f for f in rows[0] if f not in ("category", "seconds")]
        result[name] = {field: metrics.by_category(rows, field) for field in fields}
        result[name]["median seconds"] = {"all": metrics.percentile([r["seconds"] for r in rows], 0.5)}
        print(name, json.dumps(result[name]), flush=True)
    return result


def ask(name: str, services: Services, baseline: Baseline, question: dict) -> dict:
    text, docs = question["question"], selected_docs(question)
    started = time.perf_counter()
    if name == "baseline":
        chunks = baseline.search(text, docs, K)
        retrieved = time.perf_counter()
        reply, cited = baseline.answer(text, chunks)
        pages, answer, short = {f"{c.doc_id}:{c.page}" for c in cited}, reply.answer, reply.short_answer
        evidence, images, confidence = "\n\n".join(c.text for c in chunks), [], None
    else:
        hits = services.retriever.search(text, docs, k=K)
        retrieved = time.perf_counter()
        result = services.answerer.answer_from(text, hits, docs)
        if result.error:
            raise ModelUnavailable(result.error)
        pages, answer, short = {f"{e.doc_id}:{e.page}" for e in result.citations}, result.text, result.short_answer
        evidence, confidence = "\n\n".join(e.text for e in result.evidence), result.confidence
        elements = [services.store.get_element(e.element_ids[0]) for e in result.evidence if e.type != "table"]
        images = [("Image:", path) for e in elements if e.crop and (path := services.crop_path(e))]
    finished = time.perf_counter()
    verdict = services.llm.structured(JUDGE.format(question=text, answer=answer, evidence=evidence), Verdict, images)
    precision, recall = metrics.citation_scores(metrics.gold_groups(question), pages)
    return {"id": question["id"], "category": question["category"], "source": question["source"], "answer": answer,
            "short_answer": short, "expected": question["answer"], "pages": sorted(pages), "confidence": confidence,
            "correct": metrics.answer_correct(question, short or answer), "faithful": verdict.supported,
            "unsupported": verdict.unsupported_claims, "citation_precision": precision, "citation_recall": recall,
            "retrieval_seconds": retrieved - started, "generation_seconds": finished - retrieved,
            "model": services.settings.llm_model}


def answers(questions: list[dict], asker, folder: Path, systems=("baseline", "multimodal")) -> None:
    """Each result is saved at once, so an interrupted run continues with the next question."""
    done = {name: {row["id"] for row in read_jsonl(folder / f"answers-{name}.jsonl")} for name in systems}
    for question in questions:
        for name in systems:
            if question["id"] not in done[name]:
                append(folder / f"answers-{name}.jsonl", asker(name, question))
                print(name, question["id"], flush=True)


def markdown_table(title: str, rows: dict[str, dict]) -> str:
    columns = list(dict.fromkeys(c for row in rows.values() for c in row))
    show = lambda v: "" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    lines = [f"## {title}", "", "| | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    lines += [f"| {name} | " + " | ".join(show(row.get(c)) for c in columns) + " |" for name, row in rows.items()]
    return "\n".join(lines) + "\n"


def report(folder: Path = RESULTS) -> str:
    parts = ["# Evaluation results\n", "Written by `python -m evaluation.run report` from the files in this folder.\n",
             "Independence: settings were chosen on a separate tuning report. Two changes were prompted by a problem first "
             "seen on the test set: the OCR engine (scanned tables) and combining the reranker's order with the search "
             "order. Both were then chosen and checked on the tuning report only. After a first full run (platform 94%, "
             "baseline 74% correct), two more problems seen on the test set were fixed: margins shown as 0.16 instead of 16%, "
             "and a scorer that rejected -0.68% when the rounded reference was -0.7%. The answers below are from a second "
             "full run, so they are not a fully independent test of the margin fix.\n"]
    if (folder / "extraction.json").exists():
        parts.append(markdown_table("Extraction", {"value": json.loads((folder / "extraction.json").read_text())}))
    if (folder / "retrieval.json").exists():
        data = json.loads((folder / "retrieval.json").read_text())
        for metric in next(iter(data.values())):
            parts.append(markdown_table(f"Retrieval: {metric}", {name: values[metric] for name, values in data.items()}))
    rows = {name: read_jsonl(folder / f"answers-{name}.jsonl") for name in ("baseline", "multimodal")}
    if all(rows.values()):
        shared = {r["id"] for r in rows["baseline"]} & {r["id"] for r in rows["multimodal"]}
        rows = {name: [r for r in items if r["id"] in shared] for name, items in rows.items()}
        models = ", ".join(sorted({r["model"] for items in rows.values() for r in items}))
        parts.append(f"Answer results cover {len(shared)} questions answered by both systems with {models}.\n")
        for field in ("correct", "faithful", "citation_precision", "citation_recall"):
            parts.append(markdown_table(f"Answers: {field}", {n: metrics.by_category(r, field) for n, r in rows.items()}))
        by_source = {f"{name}, {source}": {"correct": sum(r["correct"] for r in chosen) / len(chosen), "questions": len(chosen)}
                     for name, items in rows.items() for source in ("generated", "real")
                     if (chosen := [r for r in items if r["source"] == source])}
        parts.append(markdown_table("Answers by document source", by_source))
        parts.append(markdown_table("Latency in seconds", {name: {
            f"{stage} {label}": metrics.percentile([r[f"{stage}_seconds"] for r in items], share)
            for stage in ("retrieval", "generation") for label, share in (("median", 0.5), ("95th percentile", 0.95))}
            for name, items in rows.items()}))
        parts.append("Faithfulness is judged by the same model family that writes the answers, which can bias it.\n")
    else:
        parts.append("Answer accuracy has not been measured yet: it needs a Gemini key.\n")
    text = "\n".join(parts)
    (folder / "report.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    arguments = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arguments.add_argument("step", choices=["extraction", "retrieval", "answers", "report"])
    arguments.add_argument("--split", choices=["test", "tuning"], default="test")
    options = arguments.parse_args()
    if options.step == "report":
        print(report())
        return
    questions = read_jsonl(Path(__file__).parent / "dataset" / f"{options.split}.jsonl")
    documents = {doc: DATA / "pdfs" / f"{doc}.pdf" for q in questions for doc in q["docs"]}
    folder = RESULTS if options.split == "test" else DATA / "tuning-results"
    services = Services(eval_settings())
    try:
        ingest(services, documents)
        if options.step == "extraction":
            result = extraction(services, json.loads((DATA / f"truth-{options.split}.json").read_text(encoding="utf-8")))
            print(json.dumps(result, indent=2))
            if options.split == "test":
                save("extraction.json", result)
            return
        baseline = Baseline(documents, services.index.encoder, LLM(services.settings))
        if options.step == "retrieval":
            result = retrieval(questions, searchers(services, baseline))
            if options.split == "test":
                save("retrieval.json", result)
        else:
            answers(questions, lambda name, question: ask(name, services, baseline, question), folder)
    except ModelUnavailable as error:
        print(f"Stopped: {error} Run the same command again to continue.")
    finally:
        services.qdrant.close()


if __name__ == "__main__":
    main()
