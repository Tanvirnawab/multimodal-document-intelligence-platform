import hashlib
import secrets
import shutil
import sqlite3
import threading
import uuid
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.models import Document, Element, ElementType
from app.services import Services
from app.settings import Settings
from generation.answer import Answer
from generation.reports import Summary
from ingestion.validate import InvalidUpload, validate
from ingestion.worker import Worker
from multimodal.llm import ModelUnavailable
from parsers.pages import render_page, viewable_pdf


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    chat_id: str | None = None
    doc_ids: list[str] | None = None
    types: list[ElementType] | None = None
    pages: list[int] | None = None


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or Settings()
    services = services or Services(settings)
    store = services.store
    worker = Worker(store, services.process)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        worker.start()
        threading.Thread(target=services.warm_up, name="warm-up", daemon=True).start()
        yield
        worker.stop(timeout=5)  # an unfinished job is still "processing" and runs again on the next start
        services.qdrant.close()

    def check_key(x_api_key: str = Header("")) -> None:
        expected = settings.api_access_key
        if expected and not secrets.compare_digest(x_api_key.encode(), expected.encode()):
            raise HTTPException(401, "Missing or wrong X-API-Key header.")

    def found(doc_id: str) -> Document:
        if doc := store.get_document(doc_id):
            return doc
        raise HTTPException(404, "Document not found.")

    app = FastAPI(title="Multimodal Document Intelligence", lifespan=lifespan)
    routes = APIRouter(dependencies=[Depends(check_key)])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @routes.post("/documents", status_code=202)
    def upload(file: UploadFile) -> Document:
        data = file.file.read(settings.max_upload_mb * 1024**2 + 1)
        try:
            kind, pages = validate(data, settings)
        except InvalidUpload as error:
            raise HTTPException(422, str(error)) from error
        sha256 = hashlib.sha256(data).hexdigest()
        if existing := store.find_sha(sha256):
            return existing
        doc = Document(id=uuid.uuid4().hex, name=file.filename or "document", sha256=sha256, kind=kind, pages=pages)
        folder = services.folder(doc.id)
        folder.mkdir(parents=True)
        (folder / "source").write_bytes(data)
        try:
            store.add_document(doc)
        except sqlite3.IntegrityError:  # the same file was uploaded at the same moment
            shutil.rmtree(folder)
            return store.find_sha(sha256)
        worker.submit(doc.id)
        return doc

    @routes.get("/documents")
    def list_documents() -> list[Document]:
        return store.list_documents()

    @routes.get("/documents/{doc_id}")
    def get_document(doc_id: str) -> Document:
        return found(doc_id)

    @routes.delete("/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str) -> None:
        found(doc_id)
        services.delete(doc_id)

    @routes.get("/documents/{doc_id}/pages/{page}/image")
    def page_image(doc_id: str, page: int, highlight: str = "") -> Response:
        """PNG of a page. `highlight` is a comma-separated list of element IDs."""
        doc = found(doc_id)
        path = viewable_pdf(services.folder(doc_id), doc.kind) if doc.paginated else None
        if path is None:
            raise HTTPException(404, "This document has no page images. Install LibreOffice to view DOCX pages.")
        elements = [store.get_element(element_id) for element_id in highlight.split(",") if element_id]
        boxes = [e.bbox for e in elements if e and e.doc_id == doc_id and e.page == page and e.bbox]
        try:
            return Response(render_page(path, page, boxes), media_type="image/png")
        except IndexError as error:
            raise HTTPException(404, "Page not found.") from error

    @routes.get("/documents/{doc_id}/elements")
    def list_elements(doc_id: str, type: ElementType | None = None, page: int | None = None) -> list[Element]:
        found(doc_id)
        return store.elements(doc_id, type, page)

    @routes.get("/elements/{element_id}/crop")
    def element_crop(element_id: str) -> FileResponse:
        element = store.get_element(element_id)
        path = services.crop_path(element) if element else None
        if path is None or not path.exists():
            raise HTTPException(404, "This element has no image.")
        return FileResponse(path, media_type="image/png")

    @routes.post("/ask")
    def ask(body: Question) -> dict:
        for doc_id in body.doc_ids or []:
            found(doc_id)
        if body.chat_id and not store.chat_exists(body.chat_id):
            raise HTTPException(404, "Chat not found.")
        chat_id = body.chat_id or store.add_chat(body.question[:80])
        answer = services.answerer.ask(body.question, chat_id, body.doc_ids or None, body.types or None, body.pages or None)
        return {"chat_id": chat_id, **answer.model_dump(mode="json")}

    @routes.get("/chats")
    def list_chats() -> list[dict]:
        return store.list_chats()

    @routes.get("/chats/{chat_id}")
    def get_chat(chat_id: str) -> list[dict]:
        if not store.chat_exists(chat_id):
            raise HTTPException(404, "Chat not found.")
        return store.messages(chat_id)

    def ready(doc_id: str) -> None:
        if found(doc_id).status != "ready":
            raise HTTPException(409, "The document is not ready yet.")

    @routes.post("/documents/{doc_id}/summary")
    def summary(doc_id: str) -> Summary:
        ready(doc_id)
        try:
            return services.reports.summarise(doc_id)
        except ModelUnavailable as error:
            raise HTTPException(503, str(error)) from error

    @routes.post("/documents/{doc_id}/financials")
    def financials(doc_id: str) -> Answer:
        ready(doc_id)
        return services.reports.analyse_financials(doc_id)

    app.include_router(routes)
    return app
