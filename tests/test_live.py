"""Calls Gemini. Run with: pytest -m live"""
import pymupdf
import pytest

from app.models import Chunk, Document, Element
from app.settings import Settings
from evaluation.make_docs import COMPANIES, build_pdf, facts
from generation.answer import Answerer
from multimodal.llm import LLM
from parsers.pages import crop
from retrieval.search import Hit
from tests.test_tables import make_table

pytestmark = pytest.mark.live


@pytest.fixture
def answer(settings, services, tmp_path):
    settings.google_api_key = Settings().google_api_key
    if not settings.google_api_key:
        pytest.skip("GOOGLE_API_KEY is not set")
    company = COMPANIES["tuning"][0]
    known = facts(company)
    data, places = build_pdf(company, known)
    with pymupdf.open(stream=data) as pdf:
        page = pdf[places["figure1"] - 1]
        top, bottom = 60, page.search_for("Figure 1")[0].y0
        crop(page, (60, top, 540, bottom), tmp_path / "chart.png")
    store = services.store
    store.add_document(Document(id="d", name="report.pdf", sha256="d", kind="pdf"))
    elements = [
        Element(id="chart", doc_id="d", type="chart", page=5, crop="chart.png", caption="Figure 1: Orders by quarter"),
        Element(id="table", doc_id="d", type="table", page=3, caption="Table 1: Income statement",
                table=make_table([["", "2024", "2025"], ["Revenue", "3,900", "4,200"]], "million"))]
    store.save_elements(elements)
    llm = LLM(settings)
    answerer = Answerer(store, services.retriever, llm, lambda element: tmp_path / element.crop)
    hits = [Hit(chunk=Chunk(id=e.id, doc_id="d", type=e.type, page=e.page, element_ids=[e.id], text=e.caption),
                score=0.9, sources=[]) for e in elements]

    def ask(question):
        result = answerer.answer_from(question, hits)
        print(llm.last_model, "|", result.text, "|", result.confidence, result.reasons)
        assert result.error == ""
        return result

    ask.orders = known["orders"]
    return ask


def test_value_is_read_from_the_chart_image(answer):
    result = answer("How many orders were received in Q3?")
    assert str(answer.orders[2]) in result.text
    assert [c.page for c in result.citations] == [5]


def test_growth_uses_a_verified_calculation(answer):
    result = answer("By what percentage did revenue change from 2024 to 2025?")
    assert "7.7%" in result.text
    assert result.calculations[0].verified


def test_missing_information_is_admitted(answer):
    result = answer("How many patents does the company hold?")
    assert not result.sufficient and result.confidence == "Low"
