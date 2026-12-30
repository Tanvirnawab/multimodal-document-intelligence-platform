import pytest

from app.models import Document, Element
from generation.reports import split_document
from retrieval.index import make_chunks
from tests.test_tables import make_table


@pytest.fixture
def reports(services):
    services.store.add_document(Document(id="d1", name="a.pdf", sha256="a", kind="pdf", status="ready"))
    elements = [Element(id=f"p{n}", doc_id="d1", type="text", page=n, order=n, text=f"Page {n}. " + "word " * 100)
                for n in range(1, 5)]
    elements.append(Element(
        id="t", doc_id="d1", type="table", page=9, order=9, caption="Consolidated income statement",
        table=make_table([["", "2022", "2023"], ["Revenue", "100", "150"]], "million")))
    services.store.save_elements(elements)
    chunks = make_chunks(elements)
    services.store.add_chunks(chunks)
    services.index.add(chunks, {})
    return services.reports


def test_split_keeps_everything_and_marks_pages(reports):
    parts = split_document(reports.store.elements("d1"), max_tokens=200)
    assert len(parts) > 1 and all(len(p) <= 801 for p in parts)
    assert all(f"[page {n}]" in "".join(parts) for n in (1, 2, 3, 4, 9))


def test_long_document_is_merged_and_stored(reports, model):
    reports.max_tokens = 300
    count = len(split_document(reports.store.elements("d1"), 300))
    part = {"overview": "part", "key_points": []}
    final = {"overview": "whole", "key_points": [{"text": "a", "pages": [2, 77]}]}
    model.replies = [part] * count + [final]
    summary = reports.summarise("d1")
    assert summary.overview == "whole" and summary.key_points[0].pages == [2]
    assert reports.summarise("d1") == summary
    assert len(model.calls) == count + 1


def test_financial_growth_is_computed(reports, model):
    model.replies = [{"answer": "Revenue rose {calc1} [1].", "calculations": [{
        "id": "calc1", "operation": "percent_change",
        "operands": [{"evidence": 1, "row": 1, "col": 1}, {"evidence": 1, "row": 1, "col": 2}]}]}]
    answer = reports.analyse_financials("d1")
    assert answer.text == "Revenue rose 50.0% [1]."
    assert reports.analyse_financials("d1") == answer
    assert len(model.calls) == 1
