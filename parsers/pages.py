"""Page images. All boxes are in points on the page as displayed, with a top-left origin."""
import io
import shutil
import subprocess
import tempfile
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageSequence

from app.models import BBox, Element


def docx_to_pdf(source: Path, target: Path) -> Path | None:
    """Convert with LibreOffice. Returns None when it is not installed."""
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office:
        return None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        work = Path(folder)
        shutil.copy(source, work / "input.docx")
        subprocess.run(
            [office, f"-env:UserInstallation={(work / 'profile').as_uri()}", "--headless",
             "--convert-to", "pdf", "--outdir", folder, str(work / "input.docx")],
            check=True, capture_output=True, timeout=300)
        shutil.move(work / "input.pdf", target)
    return target


def image_to_pdf(source: Path, target: Path) -> Path:
    with Image.open(source) as image:
        frames = [frame.convert("RGB") for frame in ImageSequence.Iterator(image)]
    frames[0].save(target, "PDF", save_all=True, append_images=frames[1:], resolution=150)
    return target


def viewable_pdf(folder: Path, kind: str) -> Path | None:
    """The PDF used for parsing and viewing, created on first use. None for a DOCX without LibreOffice."""
    source, view = folder / "source", folder / "view.pdf"
    if kind == "pdf":
        return source
    if view.exists():
        return view
    return image_to_pdf(source, view) if kind == "image" else docx_to_pdf(source, view)


def document_title(name: str, pdf_path: Path | None, elements: list[Element]) -> str:
    """File name plus the title from the PDF metadata or the first heading. Prefixed to everything that is indexed."""
    title = ""
    if pdf_path:
        with pymupdf.open(pdf_path, filetype="pdf") as pdf:
            title = (pdf.metadata.get("title") or "").strip()
    if len(title.split()) < 2 or title.lower().startswith(("microsoft word", "untitled")):
        title = next((e.text for e in elements if e.type == "heading"), "")
    return " - ".join(filter(None, [Path(name).stem, title]))[:150]


def _render(page: pymupdf.Page, dpi: int) -> tuple[Image.Image, float]:
    pixmap = page.get_pixmap(dpi=dpi, alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples), dpi / 72


def render_page(path: Path, page: int, boxes: list[BBox] = (), dpi: int = 110) -> bytes:
    """PNG of a page counted from 1. Raises IndexError for an unknown page."""
    with pymupdf.open(path, filetype="pdf") as pdf:
        if not 1 <= page <= pdf.page_count:
            raise IndexError(page)
        image, scale = _render(pdf[page - 1], dpi)
    draw = ImageDraw.Draw(image, "RGBA")
    for box in boxes:
        draw.rectangle([value * scale for value in box], fill=(255, 200, 0, 70), outline=(214, 120, 0, 255), width=3)
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def crop(page: pymupdf.Page, box: BBox, target: Path, dpi: int = 200, margin: float = 4) -> bool:
    """Save part of a page. Returns False when the box is too small to be useful."""
    image, scale = _render(page, dpi)
    x0, y0, x1, y1 = box
    area = (max(0, (x0 - margin) * scale), max(0, (y0 - margin) * scale),
            min(image.width, (x1 + margin) * scale), min(image.height, (y1 + margin) * scale))
    if area[2] - area[0] < 20 or area[3] - area[1] < 20:
        return False
    image.crop(tuple(int(value) for value in area)).save(target, "PNG")
    return True
