import subprocess
from pathlib import Path

import pymupdf

MIN_CHARACTERS = 30


def needs_ocr(page: pymupdf.Page) -> bool:
    """True when a page has almost no embedded text but does show something."""
    if len("".join(page.get_text().split())) >= MIN_CHARACTERS:
        return False
    return bool(page.get_images() or page.get_drawings())


def ocr_image(path: Path, command: str = "tesseract") -> str:
    """Text found in an image, or an empty string."""
    result = subprocess.run([command, str(path), "stdout", "--psm", "11", "-l", "eng"],
                            capture_output=True, timeout=120)
    return " ".join(result.stdout.decode("utf-8", "replace").split()) if result.returncode == 0 else ""
