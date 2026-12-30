import io
import zipfile

import pymupdf
from PIL import Image

from app.settings import Settings

IMAGE_FORMATS = ("PNG", "JPEG", "TIFF", "WEBP", "BMP")


class InvalidUpload(ValueError):
    """The message is safe to show to the user."""


def validate(data: bytes, settings: Settings) -> tuple[str, int | None]:
    """Identify a file from its content. Returns its kind and page count (None when it has no pages)."""
    if not data:
        raise InvalidUpload("The file is empty.")
    if len(data) > settings.max_upload_mb * 1024**2:
        raise InvalidUpload(f"The file is larger than {settings.max_upload_mb} MB.")
    if b"%PDF-" in data[:1024]:
        return "pdf", _pdf_pages(data, settings)
    if data.startswith(b"PK"):
        _check_docx(data, settings)
        return "docx", None
    return "image", _image_pages(data, settings)


def _check_pages(pages: int, settings: Settings) -> int:
    if pages > settings.max_pages:
        raise InvalidUpload(f"The document has {pages} pages; the limit is {settings.max_pages}.")
    return pages


def _pdf_pages(data: bytes, settings: Settings) -> int:
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            locked, pages = pdf.needs_pass, pdf.page_count
    except (RuntimeError, ValueError) as error:
        raise InvalidUpload("The PDF is corrupt and cannot be opened.") from error
    if locked:
        raise InvalidUpload("The PDF is password-protected. Remove the password and upload it again.")
    if not pages:
        raise InvalidUpload("The PDF is corrupt: it has no readable pages.")
    return _check_pages(pages, settings)


def _check_docx(data: bytes, settings: Settings) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            files = archive.infolist()
    except zipfile.BadZipFile as error:
        raise InvalidUpload("The DOCX file is corrupt and cannot be opened.") from error
    if not any(file.filename == "word/document.xml" for file in files):
        raise InvalidUpload("Unsupported file type. Upload a PDF, DOCX or image.")
    if sum(file.file_size for file in files) > settings.max_unpacked_mb * 1024**2:
        raise InvalidUpload(f"The DOCX file expands to more than {settings.max_unpacked_mb} MB.")


def _image_pages(data: bytes, settings: Settings) -> int:
    try:
        with Image.open(io.BytesIO(data), formats=IMAGE_FORMATS) as image:
            pages = getattr(image, "n_frames", 1)
            image.load()
    except Image.DecompressionBombError as error:
        raise InvalidUpload("The image has too many pixels.") from error
    except Exception as error:  # Pillow decoders raise many unrelated types on bad input
        raise InvalidUpload("Unsupported file type, or a corrupt image. Upload a PDF, DOCX or image.") from error
    return _check_pages(pages, settings)
