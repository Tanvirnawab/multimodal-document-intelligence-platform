import logging
import re
import uuid
from collections.abc import Callable
from functools import lru_cache
from io import BytesIO
from itertools import groupby
from pathlib import Path

import pymupdf
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.pipeline_options import OcrMode, PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption, WordFormatOption
from docling_core.types.doc import PictureItem, SectionHeaderItem, TableItem, TextItem, TitleItem

from app.models import VISUAL_TYPES, Element
from extraction.structure import SectionTracker, parse_label
from extraction.tables import find_unit, from_docling
from ocr.engine import needs_ocr, ocr_image
from parsers.pages import crop

log = logging.getLogger(__name__)
BATCH = 10
MIN_CLASS_CONFIDENCE = 0.5
CHARTS = {"bar_chart", "box_plot", "line_chart", "pie_chart", "scatter_plot", "other_chart", "heatmap", "scatter_chart",
          "stacked_bar_chart"}
DIAGRAMS = {"flow_chart", "engineering_drawing", "electrical_diagram", "cad_drawing"}
# "Table 3: Costs" and "Table 3." start a caption; "Table 3 shows that" is prose.
_CAPTION_START = re.compile(r"\s*[A-Za-z]+\.?\s*[\w.\-]*\w\s*([.:|–—-]|$)")
# A caption that the layout model joined to the end of the paragraph above: "... year ended. Table 3: Costs".
_CAPTION_AT_END = r"[.:!?]\s+((?:%s)\s+[\w.-]*\w\s*:\s*[^.!?]{1,150})$"
DECORATION = {"icon", "logo", "bar_code", "qr_code", "signature", "stamp"}


def visual_type(picture: PictureItem) -> str | None:
    """`chart`, `diagram` or `image`. None for decoration such as logos."""
    classification = picture.meta.classification if picture.meta else None
    best = max(classification.predictions, key=lambda p: p.confidence or 0) if classification else None
    if best is None or (best.confidence or 0) < MIN_CLASS_CONFIDENCE:
        return "image"
    if best.class_name in DECORATION:
        return None
    return "chart" if best.class_name in CHARTS else "diagram" if best.class_name in DIAGRAMS else "image"


class DocumentParser:
    def __init__(self):
        self._converter = lru_cache(maxsize=2)(self._create_converter)

    def _create_converter(self, scanned: bool) -> DocumentConverter:
        options = PdfPipelineOptions(do_ocr=scanned, do_picture_classification=True)
        if scanned:
            options.ocr_options = RapidOcrOptions(lang=["en"], mode=OcrMode.FULL_PAGE)
        return DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.DOCX],
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options),
                            InputFormat.DOCX: WordFormatOption()})

    def parse(self, doc_id: str, source: Path, crops_dir: Path, paginated: bool,
              on_page: Callable[[int, int], None]) -> tuple[list[Element], dict[str, str]]:
        """Elements in reading order, and an error message for each page that could not be read."""
        reader = _Reader(doc_id, crops_dir)
        if not paginated:
            reader.read(self._convert(source, "document.docx", scanned=False), None)
            return reader.finish(), {}

        errors: dict[str, str] = {}
        with pymupdf.open(source, filetype="pdf") as pdf:
            total = pdf.page_count
            scanned = {page.number + 1: needs_ocr(page) for page in pdf}
            for is_scan, group in groupby(range(1, total + 1), key=scanned.get):
                pages = list(group)
                for start in range(0, len(pages), BATCH):
                    batch = pages[start:start + BATCH]
                    self._read_batch(reader, pdf, source, batch, is_scan, errors)
                    on_page(batch[-1], total)
        if len(errors) == total:
            raise ValueError(f"No page could be read. First error: {next(iter(errors.values()))}")
        return reader.finish(), errors

    def _convert(self, source: Path, name: str, scanned: bool, pages: tuple[int, int] | None = None):
        # The stored file has no extension, which Docling needs, so the content is passed with a name.
        stream = DocumentStream(name=name, stream=BytesIO(source.read_bytes()))
        result = self._converter(scanned).convert(stream, **({"page_range": pages} if pages else {}))
        if result.status != ConversionStatus.SUCCESS:
            raise ValueError("; ".join(e.error_message for e in result.errors) or "The page could not be read.")
        return result.document

    def _read_batch(self, reader, pdf, source, pages, scanned, errors) -> None:
        try:
            document = self._convert(source, "document.pdf", scanned, (pages[0], pages[-1]))
        except Exception as error:  # one bad page must not lose the rest of the document
            log.warning("Pages %s to %s failed: %s", pages[0], pages[-1], error)
            if len(pages) == 1:
                errors[str(pages[0])] = str(error)[:300]
                return
            for page in pages:
                self._read_batch(reader, pdf, source, [page], scanned, errors)
            return
        reader.read(document, pdf)


class _Reader:
    """Turns Docling documents into elements. Captions and sections are resolved once all batches are read."""

    def __init__(self, doc_id: str, crops_dir: Path):
        self.doc_id, self.crops_dir = doc_id, crops_dir
        self.elements: list[Element] = []
        self.levels: dict[str, int] = {}  # heading levels by element ID

    def read(self, document, pdf: pymupdf.Document | None) -> None:
        linked = {ref.cref for item in (*document.tables, *document.pictures) for ref in item.captions}
        for item, _ in document.iterate_items(traverse_pictures=False):
            if isinstance(item, TextItem) and item.self_ref in linked:
                continue
            page, bbox = self._place(item, document)
            if isinstance(item, (SectionHeaderItem, TitleItem)):
                self._add("heading", page, bbox, text=item.text)
                self.levels[self.elements[-1].id] = item.level if isinstance(item, SectionHeaderItem) else 1
            elif isinstance(item, TableItem):
                caption = item.caption_text(document)
                self._add("table", page, bbox, caption=caption, table=from_docling(item.data, caption), pdf=pdf)
            elif isinstance(item, PictureItem):
                if kind := visual_type(item):
                    self._add(kind, page, bbox, caption=item.caption_text(document), pdf=pdf)
            elif isinstance(item, TextItem) and item.text.strip():
                self._add("text", page, bbox, text=item.text)

    @staticmethod
    def _place(item, document):
        if not item.prov:
            return None, None
        place = item.prov[0]
        box = place.bbox.to_top_left_origin(document.pages[place.page_no].size.height)
        return place.page_no, (box.l, box.t, box.r, box.b)

    def _add(self, kind: str, page, bbox, pdf=None, **fields) -> None:
        element = Element(id=uuid.uuid4().hex, doc_id=self.doc_id, type=kind, page=page, bbox=bbox,
                          order=len(self.elements), **fields)
        if pdf and page and bbox:
            name = f"{element.id}.png"
            if crop(pdf[page - 1], bbox, self.crops_dir / name):
                element.crop = name
            if kind in VISUAL_TYPES:
                if element.crop is None:
                    return  # too small to carry information
                element.text = ocr_image(self.crops_dir / name)
        self.elements.append(element)

    def finish(self) -> list[Element]:
        """Attach captions the layout model missed, then labels, units, nearby text and sections."""
        used: set[str] = set()
        for index, element in enumerate(self.elements):
            if element.type not in ("table", *VISUAL_TYPES):
                continue
            before = self._text_before(index)
            after = [e for e in self.elements[index + 1:index + 2] if e.type == "text" and e.page == element.page]
            if not element.caption:
                caption = self._caption(element, before, after, used)
                element.caption = " ".join(e.text for e in caption)
                used.update(e.id for e in caption)
            if not element.caption:
                element.caption = self._caption_at_end(element, before)
            if not element.caption and parse_label(element.text):
                element.caption = element.text[:160]  # the crop itself contains the caption
            element.label = parse_label(element.caption)
            element.nearby_text = "\n".join(e.text for e in (*before[-2:], *after) if e.id not in used)
            if element.table and not element.table.unit:
                element.table.unit = find_unit(element.caption) or find_unit(element.nearby_text)

        sections, kept = SectionTracker(), []
        for element in self.elements:
            if element.id in used:
                continue
            if element.type == "heading":
                sections.heading(element.text, self.levels.get(element.id, 1))
            element.section = sections.path
            kept.append(element)
        return kept

    def _text_before(self, index: int) -> list[Element]:
        """Up to five text elements directly above, on the same page and after any other table or visual."""
        found = []
        for element in reversed(self.elements[max(0, index - 5):index]):
            if element.type not in ("text", "heading") or element.page != self.elements[index].page:
                break
            found.insert(0, element)
        return found

    @staticmethod
    def _caption(element: Element, before: list[Element], after: list[Element], used: set[str]) -> list[Element]:
        """The elements that form a caption: one line, or a label such as "Table 1." followed by its title."""
        kinds = ("table",) if element.type == "table" else ("figure", "chart", "exhibit", "diagram")

        def starts_caption(candidate: Element) -> bool:
            return (candidate.id not in used and len(candidate.text) < 300
                    and parse_label(candidate.text).split(" ")[0] in kinds
                    and bool(_CAPTION_START.match(candidate.text)))

        for position in range(len(before) - 1, -1, -1):
            if starts_caption(before[position]):
                only_label = len(before[position].text) <= 15
                title = before[position + 1:position + 2] if only_label else []
                return [before[position], *(e for e in title if not e.text.startswith("("))]
        return [e for e in after if starts_caption(e)]

    @staticmethod
    def _caption_at_end(element: Element, before: list[Element]) -> str:
        kinds = "table" if element.type == "table" else "figure|chart|exhibit|diagram"
        match = re.search(_CAPTION_AT_END % kinds, before[-1].text, re.IGNORECASE) if before else None
        return match[1] if match else ""
