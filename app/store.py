import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from app.models import Chunk, Document, Element

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, sha256 TEXT UNIQUE NOT NULL, data TEXT NOT NULL,
    created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS elements (
    id TEXT PRIMARY KEY, doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    type TEXT NOT NULL, page INTEGER, label TEXT NOT NULL, ord INTEGER NOT NULL, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS elements_by_doc ON elements(doc_id, ord);
CREATE INDEX IF NOT EXISTS elements_by_label ON elements(label);
CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role TEXT NOT NULL, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reports (
    doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY (doc_id, kind));
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
    text, doc_id UNINDEXED, type UNINDEXED, page UNINDEXED, data UNINDEXED, tokenize='porter unicode61');
"""


def where(**filters) -> tuple[str, list]:
    """Build an AND clause; None means no filter and a list means IN."""
    clauses, values = [], []
    for column, value in filters.items():
        if value is None:
            continue
        items = list(value) if isinstance(value, (list, tuple, set)) else [value]
        clauses.append(f"{column} IN ({','.join('?' * len(items))})")
        values += items
    return " AND ".join(clauses) or "1", values


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def _query(self, sql: str, values=()) -> list[sqlite3.Row]:
        with self._connect() as db:
            return db.execute(sql, values).fetchall()

    # Documents
    def add_document(self, doc: Document) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO documents (id, sha256, data) VALUES (?, ?, ?)",
                       (doc.id, doc.sha256, doc.model_dump_json()))

    def _documents(self, clause: str = "1", values=()) -> list[Document]:
        rows = self._query(f"SELECT data FROM documents WHERE {clause} ORDER BY created, rowid", values)
        return [Document.model_validate_json(row["data"]) for row in rows]

    def get_document(self, doc_id: str) -> Document | None:
        return next(iter(self._documents("id = ?", [doc_id])), None)

    def find_sha(self, sha256: str) -> Document | None:
        return next(iter(self._documents("sha256 = ?", [sha256])), None)

    def list_documents(self) -> list[Document]:
        return self._documents()

    def update_document(self, doc_id: str, **fields) -> None:
        """Does nothing when the document has been deleted."""
        with self._connect() as db:
            for name, value in fields.items():
                db.execute("UPDATE documents SET data = json_set(data, ?, json(?)) WHERE id = ?",
                           (f"$.{name}", json.dumps(value), doc_id))

    def delete_document(self, doc_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            # Saved answers stay, but the document text stored with them as evidence goes.
            for row in db.execute("SELECT id, data FROM messages WHERE instr(data, ?)", (doc_id,)).fetchall():
                data = json.loads(row["data"])
                for item in data.get("citations", []) + data.get("evidence", []):
                    if item["doc_id"] == doc_id:
                        item |= {"text": "", "caption": ""}
                db.execute("UPDATE messages SET data = ? WHERE id = ?", (json.dumps(data), row["id"]))

    def clear_content(self, doc_id: str) -> None:
        """Remove elements and chunks but keep the document, so it can be processed again."""
        with self._connect() as db:
            db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            db.execute("DELETE FROM elements WHERE doc_id = ?", (doc_id,))
            db.execute("DELETE FROM reports WHERE doc_id = ?", (doc_id,))

    # Elements
    def save_elements(self, elements: list[Element]) -> None:
        with self._connect() as db:
            db.executemany(
                "INSERT INTO elements (id, doc_id, type, page, label, ord, data) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(e.id, e.doc_id, e.type, e.page, e.label, e.order, e.model_dump_json()) for e in elements])

    def _elements(self, **filters) -> list[Element]:
        clause, values = where(**filters)
        rows = self._query(f"SELECT data FROM elements WHERE {clause} ORDER BY doc_id, ord", values)
        return [Element.model_validate_json(row["data"]) for row in rows]

    def get_element(self, element_id: str) -> Element | None:
        return next(iter(self._elements(id=element_id)), None)

    def elements(self, doc_id: str, type=None, page: int | None = None) -> list[Element]:
        return self._elements(doc_id=doc_id, type=type, page=page)

    def find_label(self, label: str, doc_ids: list[str] | None = None) -> list[Element]:
        return self._elements(label=label, doc_id=doc_ids)

    # Stored summaries and analyses
    def get_report(self, doc_id: str, kind: str) -> str | None:
        rows = self._query("SELECT data FROM reports WHERE doc_id = ? AND kind = ?", (doc_id, kind))
        return rows[0]["data"] if rows else None

    def save_report(self, doc_id: str, kind: str, data: str) -> None:
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO reports SELECT id, ?, ? FROM documents WHERE id = ?", (kind, data, doc_id))

    # Keyword index
    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Skips chunks of a deleted document; FTS5 tables cannot have foreign keys."""
        with self._connect() as db:
            db.executemany(
                "INSERT INTO chunks (text, doc_id, type, page, data) SELECT ?, ?, ?, ?, ?"
                " WHERE EXISTS (SELECT 1 FROM documents WHERE id = ?)",
                [(c.text, c.doc_id, c.type, c.page, c.model_dump_json(), c.doc_id) for c in chunks])

    def keyword_search(self, question: str, limit: int, **filters) -> list[tuple[Chunk, float]]:
        words = re.findall(r"\w+", question)
        if not words:
            return []
        clause, values = where(**filters)
        match = " OR ".join(f'"{word}"' for word in words)  # quoted, so FTS5 operators stay plain words
        rows = self._query(f"SELECT data, -rank AS score FROM chunks WHERE chunks MATCH ? AND {clause}"
                           " ORDER BY rank LIMIT ?", [match, *values, limit])
        return [(Chunk.model_validate_json(row["data"]), row["score"]) for row in rows]

    # Chats
    def add_chat(self, title: str) -> str:
        chat_id = uuid.uuid4().hex
        with self._connect() as db:
            db.execute("INSERT INTO chats (id, title) VALUES (?, ?)", (chat_id, title))
        return chat_id

    def chat_exists(self, chat_id: str) -> bool:
        return bool(self._query("SELECT 1 FROM chats WHERE id = ?", (chat_id,)))

    def list_chats(self) -> list[dict]:
        return [dict(row) for row in self._query("SELECT * FROM chats ORDER BY created DESC, rowid DESC")]

    def add_message(self, chat_id: str, role: str, data: dict) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO messages (chat_id, role, data) VALUES (?, ?, ?)", (chat_id, role, json.dumps(data)))

    def messages(self, chat_id: str) -> list[dict]:
        rows = self._query("SELECT role, data FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,))
        return [{"role": row["role"], **json.loads(row["data"])} for row in rows]
