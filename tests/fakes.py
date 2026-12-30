"""Deterministic stand-ins, so the default suite needs no model files, key or network."""
import re
import zlib
from pathlib import Path

import pymupdf

from app.models import Element


def words(text):
    return re.findall(r"\w+", text.lower())


def bag_of_words(text, size=256):
    vector = [1e-6] * size
    for word in words(text):
        vector[zlib.crc32(word.encode()) % size] += 1
    norm = sum(v * v for v in vector) ** 0.5
    return [v / norm for v in vector]


class FakeEncoder:
    """Images are encoded by file name, so "growth.png" matches the word "growth"."""

    text_size = image_size = 256

    def text(self, texts):
        return [bag_of_words(t) for t in texts]

    def query(self, text):
        return bag_of_words(text)

    def image(self, paths):
        return [bag_of_words(Path(p).stem.replace("_", " ")) for p in paths]

    def image_query(self, text):
        return bag_of_words(text)


class FakeReranker:
    def score(self, question, texts):
        wanted = set(words(question))
        return [len(wanted & set(words(text))) / max(1, len(wanted)) for text in texts]


class FakeModel:
    """Returns queued replies and records what it was sent. A queued exception is raised."""

    def __init__(self):
        self.replies, self.calls = [], []

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.calls.append(messages[0].content)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return self.schema(**reply)


class FakeParser:
    """One text element per page, or whatever `elements` holds."""

    elements = None

    def parse(self, doc_id, source, crops_dir, paginated, on_page):
        if self.elements is not None:
            return [e.model_copy(update={"doc_id": doc_id}) for e in self.elements], {}
        with pymupdf.open(source, filetype="pdf") as pdf:
            on_page(pdf.page_count, pdf.page_count)
            return [Element(id=f"{doc_id}-{n}", doc_id=doc_id, type="text", page=n, bbox=(70, 55, 200, 80), order=n,
                            text=page.get_text()) for n, page in enumerate(pdf, start=1)], {}
