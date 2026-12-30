import httpx
import pytest
from PIL import Image

from app.models import Document, Element
from generation.answer import ungrounded
from multimodal import llm as llm_module
from retrieval.index import make_chunks
from tests.test_tables import make_table


class ApiError(Exception):
    def __init__(self, code, message=""):
        super().__init__(message)
        self.code = code


@pytest.fixture
def ask(services, model, monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda seconds: None)
    store = services.store
    for doc_id in ("d1", "d2"):
        store.add_document(Document(id=doc_id, name=f"{doc_id}.pdf", sha256=doc_id, kind="pdf", status="ready"))
    crops = services.folder("d1") / "crops"
    crops.mkdir(parents=True)
    Image.new("RGB", (50, 50), "navy").save(crops / "solar_growth.png")
    elements = [
        Element(id="t", doc_id="d1", type="table", page=3, caption="Table 1: Revenue", label="table 1", order=1,
                table=make_table([["", "2022", "2023"], ["Revenue", "3,900", "4,200"], ["Other", "-", "1"]], "million")),
        Element(id="c", doc_id="d1", type="chart", page=5, caption="Solar growth", crop="solar_growth.png", order=2),
        Element(id="p", doc_id="d2", type="text", page=7, text="Dividends were 12 cents.", order=1),
    ]
    store.save_elements(elements)
    chunks = make_chunks(elements)
    store.add_chunks(chunks)
    services.index.add(chunks, {"c": crops / "solar_growth.png"})
    chat = store.add_chat("test")

    def run(question, *replies, **filters):
        model.replies = list(replies)
        return services.answerer.ask(question, chat, **filters)

    return run


def number_of(answer, element_id):
    return next(e.number for e in answer.evidence if element_id in e.element_ids)


GROWTH = {"id": "calc1", "operation": "percent_change",
          "operands": [{"evidence": 1, "row": 1, "col": 1}, {"evidence": 1, "row": 1, "col": 2}]}


def test_calculation_is_filled_in_by_python(ask):
    answer = ask("How did Table 1 revenue change?", {
        "answer": "Revenue grew {calc1} [1].", "citations": [1], "calculations": [GROWTH]}, types=["table"])
    assert answer.text == "Revenue grew 7.7% [1]."
    assert answer.confidence == "High"
    assert answer.citations[0].page == 3


@pytest.mark.parametrize("written, shown", [
    ("{calc1} million euros", "8,100 million euros"), ("{calc1} millions", "8,100 million"), ("{calc1}", "8,100 million"),
])
def test_repeated_unit_is_removed(ask, written, shown):
    total = GROWTH | {"operation": "sum"}
    answer = ask("Total?", {"answer": f"It was {written} [1].", "short_answer": written, "calculations": [total]}, types=["table"])
    assert answer.text == f"It was {shown} [1]."
    assert answer.short_answer == shown


@pytest.mark.parametrize("written", ["{calc1}%", "{calc1} percent", "{calc1}"])
def test_repeated_percent_sign_is_removed(ask, written):
    answer = ask("Growth?", {"answer": f"It grew {written} [1].", "calculations": [GROWTH]}, types=["table"])
    assert answer.text == "It grew 7.7% [1]."


def test_unverified_calculation_is_stated(ask):
    bad = GROWTH | {"operands": [{"evidence": 1, "row": 2, "col": 1}, {"evidence": 1, "row": 2, "col": 2}]}
    answer = ask("Change?", {"answer": "It grew {calc1} [1].", "calculations": [bad]}, types=["table"])
    assert "not verified" in answer.text
    assert answer.confidence == "Low"


def test_placeholder_without_calculation(ask):
    answer = ask("Change?", {"answer": "It grew {calc2} [1]."}, types=["table"])
    assert "{" not in answer.text and answer.confidence == "Low"


def test_chart_question_sends_the_chart(ask, model):
    ask("What does the solar growth chart show?", {"answer": "It rises [1]."}, types=["chart"])
    kinds = [part["type"] for part in model.calls[0]]
    assert kinds == ["text", "text", "image"]
    assert model.calls[0][1]["text"] == "Image of evidence [1]:"


def test_invented_citations_are_removed(ask):
    answer = ask("Table 1 revenue?", {"answer": "Revenue was 4,200 million [1, 42].", "citations": [1, 99]}, types=["table"])
    assert answer.text == "Revenue was 4,200 million [1]."
    assert [c.number for c in answer.citations] == [1]
    assert answer.confidence == "Medium"


def test_unsupported_number_lowers_confidence(ask):
    answer = ask("Table 1 revenue?", {"answer": "Revenue was 9,999 million [1]."}, types=["table"])
    assert answer.confidence == "Low" and "9,999" in answer.reasons[0]


def test_no_citation_or_insufficient_is_low(ask):
    assert ask("Table 1?", {"answer": "Revenue is good."}).confidence == "Low"
    assert ask("Table 1?", {"answer": "Not stated [1].", "sufficient": False}).confidence == "Low"


@pytest.mark.parametrize("answer, expected", [
    ("4.2 billion", []), ("4,200 million", []), ("4.3 billion", ["4.3 billion"]), ("$4,200", []), ("in 2023", []),
    ("4 billion", []), ("5", ["5"]),
])
def test_ungrounded_allows_scale_and_rounding(answer, expected):
    assert ungrounded(answer, [("2023 | 4,200", "million")]) == expected


def test_evidence_question_uses_stored_citations(ask, model):
    ask("Table 1 revenue?", {"answer": "Revenue was 4,200 million [1]."}, types=["table"])
    answer = ask("Which page contains the evidence?")
    assert "page 3" in answer.text
    assert len(model.calls) == 1


def test_only_follow_ups_are_rewritten(ask, model):
    ask("What was Table 1 revenue in 2023?", {"answer": "4,200 million [1]."})
    assert len(model.calls) == 1
    answer = ask("And what about it in 2022?", {"question": "Table 1 revenue in 2022?"}, {"answer": "3,900 million [1]."})
    assert len(model.calls) == 3
    assert answer.question == "Table 1 revenue in 2022?"


def test_missing_document_is_reported_in_comparison(ask):
    answer = ask("Compare Table 1 revenue", {"answer": "Revenue was 4,200 million [1]."}, doc_ids=["d1", "d2"])
    assert {e.doc_id for e in answer.evidence} == {"d1", "d2"}
    assert any("d2.pdf" in reason for reason in answer.reasons)


def test_quota_exhaustion_still_shows_evidence(ask, model):
    daily = ApiError(429, "GenerateRequestsPerDayPerProject")
    answer = ask("Table 1 revenue?", daily, daily)
    assert len(model.calls) == 2  # main model, then fallback, without pointless retries
    assert "limit" in answer.error and answer.evidence


def test_temporary_error_is_retried(ask):
    assert ask("Table 1?", ApiError(503), {"answer": "4,200 million [1]."}).error == ""


def test_busy_model_gives_way_to_the_fallback_quickly(ask, model, services):
    used = []
    services.llm._factory = lambda name: used.append(name) or model
    assert ask("Table 1?", ApiError(503), ApiError(503), {"answer": "4,200 million [1]."}).error == ""
    assert used == [services.settings.llm_model, services.settings.llm_fallback_model]


def test_bad_key_is_reported_without_retry(ask, model):
    assert "API key" in ask("Table 1?", ApiError(401)).error
    assert len(model.calls) == 1


def test_missing_key(settings):
    with pytest.raises(llm_module.ModelUnavailable, match="GOOGLE_API_KEY"):
        llm_module.LLM(settings)._create("gemini")


def test_document_text_cannot_break_the_prompt(ask, services, model):
    services.store.update_document("d2", name="{evil}.pdf")
    ask("dividends {question} {0}", {"answer": "12 cents [1]."}, doc_ids=["d2"])
    assert "{evil}.pdf" in model.calls[0][0]["text"]


@pytest.mark.parametrize("written", ["{calc1}%", "{calc1} percent"])
def test_ratio_written_as_a_percentage_becomes_one(ask, written):
    ratio = GROWTH | {"operation": "ratio"}
    answer = ask("What share is Table 1 revenue in 2022 of 2023?", {
        "answer": f"It is {written} [1].", "short_answer": written, "citations": [1], "calculations": [ratio]}, types=["table"])
    assert answer.text == "It is 92.9% [1]."
    assert answer.short_answer == "92.9%"
    assert answer.calculations[0].operation == "percent_of"


@pytest.mark.parametrize("timeout", [ApiError(504), httpx.ReadTimeout("The read operation timed out")])
def test_timed_out_model_is_not_asked_again_before_the_fallback(ask, services, timeout):
    """Each timeout can take two minutes."""
    assert ask("Table 1?", timeout, {"answer": "4,200 million [1]."}).error == ""
    assert services.llm.last_model == services.settings.llm_fallback_model
