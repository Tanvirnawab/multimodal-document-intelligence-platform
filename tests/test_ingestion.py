import io
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import create_app
from app.models import Document
from app.store import Store
from ingestion.validate import InvalidUpload, validate
from ingestion.worker import Worker
from tests.test_api import wait_until_processed


def docx_bytes(extra=b""):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", b"<w/>" + extra)
    return out.getvalue()


def test_kind_comes_from_content(settings, make_pdf):
    assert validate(make_pdf("a", "b"), settings) == ("pdf", 2)
    assert validate(docx_bytes(), settings) == ("docx", None)
    png = io.BytesIO()
    Image.new("RGB", (10, 10)).save(png, "PNG")
    assert validate(png.getvalue(), settings) == ("image", 1)


@pytest.mark.parametrize("case, message", [
    ("text", "Unsupported"), ("empty", "empty"), ("encrypted", "password"), ("truncated", "corrupt"),
    ("large", "larger"), ("pages", "pages"), ("bomb", "expands"), ("zip", "Unsupported"),
])
def test_bad_files_are_rejected(settings, make_pdf, case, message):
    if case == "large":
        settings.max_upload_mb = 0
    if case == "pages":
        settings.max_pages = 1
    if case == "bomb":
        settings.max_unpacked_mb = 1
    plain_zip = io.BytesIO()
    with zipfile.ZipFile(plain_zip, "w") as archive:
        archive.writestr("a.txt", "a")
    data = {
        "text": b"just text", "empty": b"", "truncated": b"%PDF-1.7\nnothing here",
        "encrypted": make_pdf("a", encryption=5, owner_pw="o", user_pw="u"),
        "large": make_pdf("a"), "pages": make_pdf("a", "b"),
        "bomb": docx_bytes(b"0" * 2_000_000), "zip": plain_zip.getvalue(),
    }[case]
    with pytest.raises(InvalidUpload, match=message):
        validate(data, settings)


@pytest.fixture
def client(settings, services):
    with TestClient(create_app(settings, services)) as client:
        yield client


def upload(client, data, name="report.pdf"):
    return client.post("/documents", files={"file": (name, data)})


def test_upload_list_delete(client, settings, make_pdf):
    created = upload(client, make_pdf("a"))
    assert created.status_code == 202
    doc_id = created.json()["id"]
    assert client.get(f"/documents/{doc_id}").json()["pages"] == 1
    wait_until_processed(client, doc_id)
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get(f"/documents/{doc_id}").status_code == 404
    assert not (settings.data_dir / "documents" / doc_id).exists()


def test_same_bytes_return_same_document(client, make_pdf):
    data = make_pdf("a")
    assert upload(client, data).json()["id"] == upload(client, data, "copy.pdf").json()["id"]


def test_same_non_ascii_name_for_different_files(client, make_pdf):
    name = "отчёт 年報.pdf"
    upload(client, make_pdf("a"), name)
    upload(client, make_pdf("b"), name)
    documents = client.get("/documents").json()
    assert [d["name"] for d in documents] == [name, name]
    assert len({d["id"] for d in documents}) == 2


def test_invalid_upload_returns_message(client):
    response = upload(client, b"text")
    assert response.status_code == 422
    assert "Unsupported" in response.json()["detail"]


def run_worker(store, process, submit=()):
    worker = Worker(store, process)
    worker.start()
    for doc_id in submit:
        worker.submit(doc_id)
    worker.stop()


def test_worker_resumes_interrupted_jobs(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    store.add_document(Document(id="d1", name="a", sha256="1", kind="pdf", status="processing"))
    store.add_document(Document(id="d2", name="b", sha256="2", kind="pdf", status="ready"))
    seen = []
    run_worker(store, seen.append)
    assert seen == ["d1"]
    assert store.get_document("d1").status == "ready"


def test_worker_records_failure_and_continues(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    for doc_id in ("bad", "good"):
        store.add_document(Document(id=doc_id, name=doc_id, sha256=doc_id, kind="pdf"))

    def process(doc_id):
        if doc_id == "bad":
            raise ValueError("cannot parse")

    run_worker(store, process)
    assert store.get_document("bad").status == "failed"
    assert "cannot parse" in store.get_document("bad").error
    assert store.get_document("good").status == "ready"


def test_document_deleted_while_processing(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    store.add_document(Document(id="d1", name="a", sha256="1", kind="pdf"))
    run_worker(store, store.delete_document)
    assert store.list_documents() == []
