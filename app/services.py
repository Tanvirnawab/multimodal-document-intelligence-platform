import logging
import shutil
from pathlib import Path

from qdrant_client import QdrantClient

from app.models import VISUAL_TYPES, Element
from app.settings import Settings
from app.store import Store
from embeddings.models import Encoder, LocalEncoder, Reranker
from generation.answer import Answerer
from generation.reports import Reports
from multimodal.llm import LLM
from parsers.pages import document_title, viewable_pdf
from retrieval.index import VectorIndex, make_chunks
from retrieval.search import Retriever

log = logging.getLogger(__name__)


class Services:
    """Builds the application objects. Arguments replace the real models in tests."""

    def __init__(self, settings: Settings, encoder: Encoder | None = None, reranker=None, llm: LLM | None = None,
                 parser=None):
        self.settings = settings
        self.store = Store(settings.data_dir / "platform.sqlite")
        self.qdrant = (QdrantClient(url=settings.qdrant_url) if settings.qdrant_url
                       else QdrantClient(path=str(settings.data_dir / "qdrant")))
        self.index = VectorIndex(self.qdrant, encoder or LocalEncoder(settings))
        self.retriever = Retriever(self.store, self.index, reranker or Reranker(settings))
        self.llm = llm or LLM(settings)
        self.answerer = Answerer(self.store, self.retriever, self.llm, self.crop_path)
        self.reports = Reports(self.store, self.llm, self.answerer, settings.max_input_tokens)
        self._parser = parser

    def warm_up(self) -> None:
        """Load the search models, which takes up to a minute, before someone asks the first question."""
        try:
            self.index.encoder.query("warm up")
            self.index.encoder.image_query("warm up")
            self.retriever.reranker.score("warm up", ["warm up"])
        except Exception:  # for example no network on the first start; the first question will try again
            log.exception("The search models could not be loaded")

    def folder(self, doc_id: str) -> Path:
        return self.settings.data_dir / "documents" / doc_id

    def crop_path(self, element: Element) -> Path | None:
        return self.folder(element.doc_id) / "crops" / element.crop if element.crop else None

    @property
    def parser(self):
        if self._parser is None:
            from parsers.document import DocumentParser  # Docling takes seconds to import
            self._parser = DocumentParser()
        return self._parser

    def process(self, doc_id: str) -> None:
        """Parse and index one document. Runs in the worker thread."""
        try:
            self._process(doc_id)
        finally:
            if self.store.get_document(doc_id) is None:  # deleted meanwhile; remove what was written after that
                self.delete(doc_id)

    def _process(self, doc_id: str) -> None:
        doc, folder, store = self.store.get_document(doc_id), self.folder(doc_id), self.store
        store.clear_content(doc_id)  # an interrupted run may have left part of the content
        self.index.delete(doc_id)
        crops = folder / "crops"
        shutil.rmtree(crops, ignore_errors=True)
        crops.mkdir(parents=True)

        pdf = viewable_pdf(folder, doc.kind)
        store.update_document(doc_id, paginated=pdf is not None, page_errors={})
        elements, page_errors = self.parser.parse(
            doc_id, pdf or folder / "source", crops, paginated=pdf is not None,
            on_page=lambda done, total: store.update_document(doc_id, pages_done=done, pages=total))
        store.update_document(doc_id, page_errors=page_errors)
        store.save_elements(elements)
        title = document_title(doc.name, pdf, elements)
        store.update_document(doc_id, title=title)
        chunks = make_chunks(elements, title)
        store.add_chunks(chunks)
        self.index.add(chunks, {e.id: self.crop_path(e) for e in elements if e.crop and e.type in VISUAL_TYPES})

    def delete(self, doc_id: str) -> None:
        self.store.delete_document(doc_id)
        self.index.delete(doc_id)
        shutil.rmtree(self.folder(doc_id), ignore_errors=True)
