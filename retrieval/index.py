import threading
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from app.models import VISUAL_TYPES, Chunk, Element
from embeddings.models import Encoder
from extraction.tables import chunks as table_chunks

COLLECTION = "elements"
MAX_CHARS = 1200


def _split(text: str, limit: int) -> list[str]:
    parts, current = [], ""
    for word in text.split():
        if current and len(current) + len(word) + 1 > limit:
            parts.append(current)
            current = ""
        current = f"{current} {word}".strip()
    return parts + [current] if current else parts


def make_chunks(elements: list[Element], title: str = "") -> list[Chunk]:
    """Text is merged up to MAX_CHARS inside one section and page. Tables and visuals stay separate.

    Every chunk starts with the document title, because similar reports contain nearly identical tables.
    """
    result: list[Chunk] = []
    group: list[Element] = []

    def add(element: Element, ids: list[str], body: str) -> None:
        text = "\n".join(filter(None, [" > ".join(filter(None, [title, *element.section])), body]))
        result.append(Chunk(id=str(uuid.uuid4()), doc_id=element.doc_id, type=element.type, page=element.page,
                            element_ids=ids, text=text))

    def flush() -> None:
        if group:
            add(group[0], [e.id for e in group], "\n".join(e.text for e in group))
            group.clear()

    for element in elements:
        if element.type == "text":
            if group and (element.section != group[0].section or element.page != group[0].page
                          or sum(len(e.text) for e in group) + len(element.text) > MAX_CHARS):
                flush()
            if len(element.text) > MAX_CHARS:
                for part in _split(element.text, MAX_CHARS):
                    add(element, [element.id], part)
            elif element.text.strip():
                group.append(element)
        elif element.type == "table":
            for part in table_chunks(element.table) if element.table else [element.text]:
                add(element, [element.id], "\n".join(filter(None, [element.caption, part])))
        elif element.type in VISUAL_TYPES:
            body = [f"{element.type}: {element.caption}", element.text[:600], element.nearby_text[:600]]
            add(element, [element.id], "\n".join(filter(None, body)))
    flush()
    return result


class VectorIndex:
    def __init__(self, client: QdrantClient, encoder: Encoder):
        self.client, self.encoder = client, encoder
        self._lock = threading.Lock()  # embedded Qdrant is not thread-safe
        if not client.collection_exists(COLLECTION):
            cosine = models.Distance.COSINE
            client.create_collection(COLLECTION, vectors_config={
                "text": models.VectorParams(size=encoder.text_size, distance=cosine),
                "image": models.VectorParams(size=encoder.image_size, distance=cosine)})

    def add(self, chunks: list[Chunk], crops: dict[str, Path]) -> None:
        """`crops` maps element IDs of visuals to image files."""
        for start in range(0, len(chunks), 64):
            batch = chunks[start:start + 64]
            vectors = [{"text": vector} for vector in self.encoder.text([c.text for c in batch])]
            visual = [i for i, c in enumerate(batch) if c.type in VISUAL_TYPES and c.element_ids[0] in crops]
            for i, vector in zip(visual, self.encoder.image([crops[batch[i].element_ids[0]] for i in visual])):
                vectors[i]["image"] = vector
            points = [models.PointStruct(id=c.id, vector=v, payload=c.model_dump()) for c, v in zip(batch, vectors)]
            with self._lock:
                self.client.upsert(COLLECTION, points, wait=True)

    def _search(self, vector, using, limit, filters) -> list[tuple[Chunk, float]]:
        conditions = [models.FieldCondition(key=key, match=models.MatchAny(any=list(values)))
                      for key, values in filters.items() if values is not None]
        with self._lock:
            points = self.client.query_points(COLLECTION, query=vector, using=using, limit=limit, with_payload=True,
                                              query_filter=models.Filter(must=conditions)).points
        return [(Chunk(**point.payload), point.score) for point in points]

    def search_text(self, question: str, limit: int, **filters) -> list[tuple[Chunk, float]]:
        """Filters: doc_id, type, page. Each is a list, or None for no filter."""
        return self._search(self.encoder.query(question), "text", limit, filters)

    def search_image(self, question: str, limit: int, **filters) -> list[tuple[Chunk, float]]:
        return self._search(self.encoder.image_query(question), "image", limit, filters)

    def delete(self, doc_id: str) -> None:
        condition = models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
        with self._lock:
            self.client.delete(COLLECTION, models.FilterSelector(filter=models.Filter(must=[condition])), wait=True)

    def count(self) -> int:
        with self._lock:
            return self.client.count(COLLECTION).count
