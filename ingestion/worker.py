import logging
import queue
import threading
from collections.abc import Callable

from app.store import Store

log = logging.getLogger(__name__)


class Worker:
    """Processes one document at a time in a background thread.

    shortcut: one in-process worker; move to a job queue when several API processes are needed.
    """

    def __init__(self, store: Store, process: Callable[[str], None]):
        self.store, self.process = store, process
        self._jobs: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="ingestion", daemon=True)

    def start(self) -> None:
        for doc in self.store.list_documents():
            if doc.status in ("queued", "processing"):
                self.submit(doc.id)
        self._thread.start()

    def submit(self, doc_id: str) -> None:
        self._jobs.put(doc_id)

    def stop(self, timeout: float | None = None) -> None:
        self._jobs.put(None)
        self._thread.join(timeout)

    def _run(self) -> None:
        while (doc_id := self._jobs.get()) is not None:
            if self.store.get_document(doc_id) is None:
                continue
            self.store.update_document(doc_id, status="processing", pages_done=0, error="")
            try:
                self.process(doc_id)
                self.store.update_document(doc_id, status="ready")
            except Exception as error:  # one bad document must not stop the queue
                if self.store.get_document(doc_id) is None:
                    log.info("Document %s was deleted while processing", doc_id)
                    continue
                log.exception("Processing failed for %s", doc_id)
                self.store.update_document(doc_id, status="failed", error=str(error) or type(error).__name__)
