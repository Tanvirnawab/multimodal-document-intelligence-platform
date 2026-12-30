from pydantic import BaseModel

from app.models import VISUAL_TYPES, Chunk, Element
from app.store import Store
from retrieval.index import VectorIndex, make_chunks
from retrieval.query import Query, analyse

CANDIDATES = 24
RERANK_K = 5  # small, so that the first places of each order weigh most
STRONG_IMAGE = 0.35  # CLIP text-to-image cosine; on the tuning set, unrelated charts scored up to 0.33


class Hit(BaseModel):
    chunk: Chunk
    score: float  # reranker score, 0 to 1
    sources: list[str]


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), start=1):
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


class Retriever:
    def __init__(self, store: Store, index: VectorIndex, reranker=None):
        """Without a reranker, results keep their fused order (used in evaluation)."""
        self.store, self.index, self.reranker = store, index, reranker

    def search(self, question: str, doc_ids: list[str] | None = None, types: list[str] | None = None,
               pages: list[int] | None = None, k: int = 8) -> list[Hit]:
        query = analyse(question)
        if doc_ids and len(doc_ids) > 1:
            share = max(1, k // len(doc_ids))
            return [hit for doc_id in doc_ids for hit in self._search(query, [doc_id], types, pages, share)]
        return self._search(query, doc_ids, types, pages, k)

    def _search(self, query: Query, doc_ids, types, pages, k) -> list[Hit]:
        filters = {"doc_id": doc_ids, "type": types, "page": pages}
        found = {
            "semantic": self.index.search_text(query.text, 30, **filters),
            "keyword": self.store.keyword_search(query.text, 30, **filters),
            "image": self.index.search_image(query.text, 10, **filters),
        }
        if "visual" not in query.wants:  # CLIP always returns something; ignore it unless it is a clear match
            found["image"] = [(chunk, score) for chunk, score in found["image"] if score >= STRONG_IMAGE]
        for want, wanted_types in (("table", ("table",)), ("visual", VISUAL_TYPES)):
            allowed = [t for t in wanted_types if types is None or t in types]
            if want in query.wants and allowed:
                found[want] = self.index.search_text(query.text, 10, **(filters | {"type": allowed}))
        required = self._required(query, filters)

        chunks: dict[str, Chunk] = {c.key: c for c in required}
        for results in found.values():
            for chunk, _ in results:
                chunks.setdefault(chunk.key, chunk)
        rankings = {name: [chunk.key for chunk, _ in results] for name, results in found.items()}
        fused = [key for key, _ in rrf(list(rankings.values()))][:CANDIDATES]

        reserved = [c.key for c in required]
        if found["image"] and found["image"][0][1] >= STRONG_IMAGE:
            reserved.append(found["image"][0][0].key)
        keys = list(dict.fromkeys(reserved + fused))
        if self.reranker:
            scores = dict(zip(keys, self.reranker.score(query.text, [chunks[key].text for key in keys])))
            reranked = sorted(keys, key=lambda key: -scores[key])
            # The reranker is better at picking the best result, search at not losing any, so both orders count.
            ranked = [key for key, _ in rrf([reranked, reranked, fused], k=RERANK_K)]
        else:
            scores, ranked = dict.fromkeys(keys, 0.0), fused
        chosen = set(list(dict.fromkeys(reserved + ranked))[:k])
        return [Hit(chunk=chunks[key], score=scores[key],
                    sources=[name for name, ranking in rankings.items() if key in ranking]
                    + (["reference"] if key in reserved[:len(required)] else []))
                for key in dict.fromkeys(ranked + reserved) if key in chosen]

    def _required(self, query: Query, filters: dict) -> list[Chunk]:
        """Tables, figures and pages the question names."""
        elements: list[Element] = []
        for label in query.labels:
            elements += [e for e in self.store.find_label(label, filters["doc_id"])
                         if e.type in ("table", *VISUAL_TYPES)
                         and all(values is None or value in values
                                 for value, values in ((e.type, filters["type"]), (e.page, filters["page"])))]
        # shortcut: a label repeated across many documents fills the results; ask the user to pick one if that happens
        titles = {doc.id: doc.title for doc in self.store.list_documents()}
        chunks = [make_chunks([element], titles.get(element.doc_id, ""))[0] for element in elements[:4]]
        if query.pages and filters["page"] is None:
            chunks += [c for c, _ in self.index.search_text(query.text, 3, **(filters | {"page": query.pages}))]
        return chunks
