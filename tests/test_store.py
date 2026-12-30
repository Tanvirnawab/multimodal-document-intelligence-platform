import pytest

from app.models import Cell, Document, Element, Table
from app.store import Store


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    store.add_document(Document(id="d1", name="report.pdf", sha256="abc", kind="pdf"))
    return store


def table_element(**changes):
    cells = [Cell(row=0, col=0, text="Revenue", col_span=2, header=True), Cell(row=1, col=1, text="4,200")]
    fields = dict(
        id="e1", doc_id="d1", type="table", page=3, bbox=(1, 2, 3.5, 4), section=["Results", "Revenue"],
        caption="Table 12: Revenue", label="table 12", order=5, table=Table(n_rows=2, n_cols=2, cells=cells, unit="million"),
    )
    return Element(**(fields | changes))


def test_element_round_trip_preserves_structure(store):
    element = table_element()
    store.save_elements([element])
    assert store.get_element("e1") == element


def test_elements_are_ordered_and_filtered(store):
    store.save_elements([table_element(), table_element(id="e0", type="text", page=1, order=1, table=None)])
    assert [e.id for e in store.elements("d1")] == ["e0", "e1"]
    assert [e.id for e in store.elements("d1", type="table")] == ["e1"]
    assert [e.id for e in store.elements("d1", page=1)] == ["e0"]


def test_find_label_respects_document_filter(store):
    store.save_elements([table_element()])
    assert [e.id for e in store.find_label("table 12")] == ["e1"]
    assert store.find_label("table 12", ["other"]) == []


def test_delete_document_removes_elements(store):
    store.save_elements([table_element()])
    store.delete_document("d1")
    assert store.get_document("d1") is None
    assert store.get_element("e1") is None


def test_document_update_and_sha_lookup(store):
    store.update_document("d1", status="ready", page_errors={"4": "bad page"})
    assert store.find_sha("abc").status == "ready"
    assert store.list_documents()[0].page_errors == {"4": "bad page"}
    store.update_document("d1", page_errors={})
    assert store.get_document("d1").page_errors == {}


def test_chat_messages_round_trip(store):
    chat = store.add_chat("Revenue?")
    store.add_message(chat, "user", {"text": "Revenue?"})
    store.add_message(chat, "assistant", {"text": "4,200", "citations": []})
    assert store.list_chats()[0]["title"] == "Revenue?"
    assert [(m["role"], m["text"]) for m in store.messages(chat)] == [("user", "Revenue?"), ("assistant", "4,200")]


def test_delete_document_removes_its_evidence_from_chats(store):
    chat = store.add_chat("Revenue")
    evidence = [{"doc_id": doc, "text": f"text of {doc}", "caption": f"caption of {doc}", "doc_name": doc, "page": 3}
                for doc in ("d1", "d2")]
    store.add_message(chat, "user", {"text": "Revenue?"})
    store.add_message(chat, "assistant", {"text": "4,200 [1]", "citations": evidence[:1], "evidence": evidence})
    store.delete_document("d1")
    question, answer = store.messages(chat)
    assert question["text"] == "Revenue?" and answer["text"] == "4,200 [1]"
    assert "of d1" not in str(answer) and "text of d2" in str(answer)
    assert answer["citations"][0]["page"] == 3
