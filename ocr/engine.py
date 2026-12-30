"""OCR with RapidOCR, which runs the PaddleOCR models on ONNX Runtime."""
import threading
from functools import lru_cache
from pathlib import Path

import pymupdf

MIN_CHARACTERS = 30
_lock = threading.Lock()


def needs_ocr(page: pymupdf.Page) -> bool:
    """True when a page has almost no embedded text but does show something."""
    if len("".join(page.get_text().split())) >= MIN_CHARACTERS:
        return False
    return bool(page.get_images() or page.get_drawings())


@lru_cache(maxsize=1)
def _engine():
    from rapidocr import RapidOCR  # slow import
    return RapidOCR()


def ocr_image(path: Path) -> str:
    """Text found in an image, or an empty string."""
    with _lock:
        return " ".join(_engine()(str(path)).txts or ())
