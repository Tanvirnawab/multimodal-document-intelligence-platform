from pathlib import Path

import pytest

from retrieval.index import make_chunks
from retrieval.query import analyse
from retrieval.search import Retriever, rrf
from tests.fakes import FakeReranker
from tests.test_index import element, index, store  # noqa: F401  (fixtures)
from tests.test_tables import make_table


@pytest.fixture
def retriever(store, index):  # noqa: F811
    elements = [element(f"p{n}", text=f"filler revenue paragraph {n}", page=n, section=(f"S{n}",), order=n)
                for n in range(1, 13)]
    elements += [
        element("t12", "table", page=20, order=20, label="table 12", caption="Table 12: Headcount",
                table=make_table([["Region", "Staff"], ["North", "14"]])),
        element("chart", "chart", page=21, order=21, crop="chart.png"),
        element("other", text="revenue in the second document", doc_id="d2"),
    ]
    store.save_elements(elements)
    chunks = make_chunks(elements)
    store.add_chunks(chunks)
    index.add(chunks, {"chart": Path("solar_growth.png")})
    return Retriever(store, index, FakeReranker())


def ids(hits):
    return [hit.chunk.element_ids[0] for hit in hits]


def test_analyse():
    query = analyse("Compare Table 12 on page 40 with the revenue chart")
    assert (query.labels, query.pages) == (["table 12"], [40])
    assert query.wants == {"visual", "table", "compare"}


def test_rrf_matches_hand_calculation():
    fused = dict(rrf([["a", "b"], ["b", "c"], ["b", "b"]], k=60))
    assert fused == pytest.approx({"a": 1 / 61, "b": 1 / 62 + 1 / 61 + 1 / 61, "c": 1 / 62})


def test_named_table_is_always_included(retriever):
    hits = retriever.search("What does revenue paragraph Table 12 say about filler revenue?", ["d1"], k=3)
    assert "t12" in ids(hits)
    assert "reference" in next(h for h in hits if ids([h]) == ["t12"]).sources


def test_strong_image_match_survives_a_low_text_score(retriever):
    hits = retriever.search("solar growth filler revenue paragraph", ["d1"], k=3)
    scores = {hit.chunk.element_ids[0]: hit.score for hit in hits}
    assert "chart" in scores and scores["chart"] < min(s for key, s in scores.items() if key != "chart")


def test_weak_image_matches_do_not_crowd_out_text(retriever):
    hits = retriever.search("which paragraph covers filler", ["d1"], k=20)
    assert all("image" not in hit.sources for hit in hits)


def test_reranker_and_search_order_are_combined(retriever):
    """A page that search ranks first must not vanish because the reranker dislikes it."""
    retriever.reranker = None
    first = ids(retriever.search("filler revenue paragraph 7", ["d1"], k=1))[0]
    retriever.reranker = type("R", (), {"score": lambda self, q, texts: [0.0] + [0.5] * (len(texts) - 1)})()
    assert first in ids(retriever.search("filler revenue paragraph 7", ["d1"], k=8))


def test_every_selected_document_is_represented(retriever):
    hits = retriever.search("filler revenue paragraph", ["d1", "d2"], k=4)
    assert {hit.chunk.doc_id for hit in hits} == {"d1", "d2"}


def test_filters_and_result_limit(retriever):
    assert ids(retriever.search("revenue", types=["table"])) == ["t12"]
    assert ids(retriever.search("revenue", ["d1"], pages=[3])) == ["p3"]
    assert len(retriever.search("filler revenue paragraph", k=5)) == 5


def test_page_named_in_question(retriever):
    assert "p7" in ids(retriever.search("what is on page 7", ["d1"], k=3))


def test_works_without_a_reranker(retriever):
    retriever.reranker = None
    assert len(retriever.search("revenue", k=4)) == 4
