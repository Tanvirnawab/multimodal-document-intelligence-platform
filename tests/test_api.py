import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from app.models import Document


def test_health(settings, services):
    with TestClient(create_app(settings, services)) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_access_key_is_enforced(settings, services):
    settings.api_access_key = "secret"
    with TestClient(create_app(settings, services)) as client:
        assert client.get("/documents").status_code == 401
        assert client.get("/documents", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/documents", headers={"X-API-Key": "secret"}).status_code == 200
        assert client.get("/health").status_code == 200


@pytest.fixture
def client(settings, services):
    with TestClient(create_app(settings, services)) as client:
        yield client


def wait_until_processed(client, doc_id):
    for _ in range(200):
        if client.get(f"/documents/{doc_id}").json()["status"] in ("ready", "failed"):
            return
        time.sleep(0.02)
    raise TimeoutError(doc_id)


def upload(client, data, name="report.pdf"):
    doc_id = client.post("/documents", files={"file": (name, data)}).json()["id"]
    wait_until_processed(client, doc_id)
    return doc_id


def test_upload_to_cited_highlight(client, make_pdf, model):
    doc_id = upload(client, make_pdf("Revenue was 4,200 million.", "Weather was mild."))
    model.replies = [{"answer": "Revenue was 4,200 million [1].", "citations": [1]}]
    answer = client.post("/ask", json={"question": "What was revenue?", "doc_ids": [doc_id]}).json()
    citation = answer["citations"][0]
    assert (citation["page"], answer["confidence"]) == (1, "High")
    url = f"/documents/{doc_id}/pages/1/image"
    plain = client.get(url)
    marked = client.get(url, params={"highlight": ",".join(citation["element_ids"])})
    assert plain.headers["content-type"] == "image/png"
    assert plain.content != marked.content
    assert [m["role"] for m in client.get(f"/chats/{answer['chat_id']}").json()] == ["user", "assistant"]


def test_title_is_searchable(client, services, make_pdf):
    upload(client, make_pdf("Profit rose."), "acme-2025.pdf")
    assert services.store.keyword_search("acme", 5)


def test_search_models_load_at_startup(settings, services):
    loaded = threading.Event()
    services.retriever.reranker.score = lambda *args: loaded.set()
    with TestClient(create_app(settings, services)):
        assert loaded.wait(5)


def test_missing_things_are_404(client, make_pdf):
    doc_id = upload(client, make_pdf("a"))
    for url in ("/documents/x", "/documents/x/elements", f"/documents/{doc_id}/pages/9/image", "/elements/x/crop", "/chats/x"):
        assert client.get(url).status_code == 404, url
    assert client.post("/ask", json={"question": "a", "doc_ids": ["x"]}).status_code == 404
    assert client.post("/ask", json={"question": "a", "chat_id": "x"}).status_code == 404
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_delete_leaves_nothing_behind(client, services, make_pdf):
    doc_id = upload(client, make_pdf("Revenue"))
    assert services.index.count() == 1
    client.delete(f"/documents/{doc_id}")
    assert services.index.count() == 0
    assert services.store.keyword_search("revenue", 5) == []
    assert not services.folder(doc_id).exists()


@pytest.mark.parametrize("moment", ["while parsing", "while indexing"])
def test_deleted_while_processing_leaves_nothing_behind(services, make_pdf, moment):
    services.store.add_document(Document(id="d1", name="a", sha256="a", kind="pdf"))
    folder = services.folder("d1")
    folder.mkdir(parents=True)
    (folder / "source").write_bytes(make_pdf("Revenue"))
    owner, name = (services.parser, "parse") if moment == "while parsing" else (services.index, "add")
    original = getattr(owner, name)

    def delete_first(*args, **options):
        result = original(*args, **options) if name == "parse" else None
        services.delete("d1")
        (folder / "crops").mkdir(parents=True)  # a crop written just after the deletion
        return result or original(*args, **options)

    setattr(owner, name, delete_first)
    try:
        services.process("d1")
    except sqlite3.IntegrityError:
        pass  # the worker ignores errors of deleted documents
    assert services.index.count() == 0
    assert services.store.get_element("d1-1") is None
    assert not folder.exists()
