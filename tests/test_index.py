from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from app.models import Document, Element
from app.store import Store
from retrieval.index import VectorIndex, make_chunks
from tests.fakes import FakeEncoder
from tests.test_tables import make_table


def element(id, type="text", text="", page=1, section=("A",), doc_id="d1", **fields):
    return Element(id=id, doc_id=doc_id, type=type, text=text, page=page, section=list(section), **fields)


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    for doc_id in ("d1", "d2"):
        store.add_document(Document(id=doc_id, name=doc_id, sha256=doc_id, kind="pdf"))
    return store


@pytest.fixture
def index():
    return VectorIndex(QdrantClient(":memory:"), FakeEncoder())


def test_text_merges_only_within_section_and_page():
    chunks = make_chunks([element("1", text="one"), element("2", text="two"), element("3", text="three", section=("B",)),
                          element("4", text="four", page=2, section=("B",))])
    assert [c.element_ids for c in chunks] == [["1", "2"], ["3"], ["4"]]
    assert chunks[0].text == "A\none\ntwo"


def test_chunks_name_their_document():
    chunks = make_chunks([element("1", text="one"), element("t", "table", table=make_table([["a"], ["1"]]))], "Acme Report")
    assert all(c.text.startswith("Acme Report > A\n") for c in chunks)


def test_long_text_is_split_without_loss():
    text = " ".join(f"word{n}" for n in range(600))
    chunks = make_chunks([element("1", text=text)])
    assert len(chunks) > 1 and all(len(c.text) <= 1300 for c in chunks)
    assert " ".join(c.text.removeprefix("A\n") for c in chunks) == text


def test_table_parts_share_a_key_and_uncaptioned_visuals_are_kept():
    table = make_table([["Item", "Value"]] + [[f"i{n}", str(n)] for n in range(45)])
    chunks = make_chunks([element("t", "table", table=table, caption="Table 1"), element("v", "chart", crop="v.png")])
    assert [c.key for c in chunks] == ["t", "t", "t", "v"]


def test_vector_filters_and_delete(index):
    chunks = make_chunks([
        element("1", text="revenue grew"), element("2", text="revenue fell", doc_id="d2", page=4),
        element("3", "chart", caption="Revenue", crop="3.png")])
    index.add(chunks, {"3": Path("growth.png")})
    ids = lambda results: {c.element_ids[0] for c, _ in results}
    assert ids(index.search_text("revenue", 9)) == {"1", "2", "3"}
    assert ids(index.search_text("revenue", 9, doc_id=["d2"], page=[4])) == {"2"}
    assert ids(index.search_text("revenue", 9, type=["chart"])) == {"3"}
    assert ids(index.search_image("growth", 9)) == {"3"}
    index.delete("d1")
    assert index.count() == 1


def test_keyword_filters_and_delete(store):
    store.add_chunks(make_chunks([element("1", text="net revenue"), element("2", text="revenue", doc_id="d2", page=4)]))
    found = lambda **filters: [c.element_ids[0] for c, _ in store.keyword_search("revenues", 9, **filters)]
    assert set(found()) == {"1", "2"}
    assert found(doc_id=["d2"]) == found(page=[4]) == ["2"]
    assert found(type=["table"]) == []
    store.delete_document("d2")
    assert found() == ["1"]


def test_chunks_of_a_deleted_document_are_not_stored(store):
    store.delete_document("d1")
    store.add_chunks(make_chunks([element("1", text="ghost")]))
    assert store.keyword_search("ghost", 9) == []


@pytest.mark.parametrize("question", ['"', "*", "AND", "a AND OR NOT", "C++ (x:y) ^2 -z", 'say "hi', "", "???", "NEAR(a b)"])
def test_search_syntax_is_treated_as_plain_text(store, question):
    store.add_chunks(make_chunks([element("1", text="hello")]))
    store.keyword_search(question, 5)
