from typing import Literal

from pydantic import BaseModel

ElementType = Literal["text", "heading", "table", "chart", "diagram", "image"]
VISUAL_TYPES = ("chart", "diagram", "image")
BBox = tuple[float, float, float, float]


class Cell(BaseModel):
    row: int
    col: int
    text: str
    row_span: int = 1
    col_span: int = 1
    header: bool = False


class Table(BaseModel):
    n_rows: int
    n_cols: int
    cells: list[Cell]
    unit: str = ""


class Element(BaseModel):
    id: str
    doc_id: str
    type: ElementType
    page: int | None = None  # from 1; None when the format has no pages
    bbox: BBox | None = None  # PDF points, top-left origin
    section: list[str] = []
    caption: str = ""
    label: str = ""  # normalised, e.g. "table 12"
    order: int = 0
    text: str = ""
    nearby_text: str = ""
    table: Table | None = None
    crop: str | None = None  # file name inside the document's crops folder


class Document(BaseModel):
    id: str
    name: str
    sha256: str
    kind: Literal["pdf", "docx", "image"]
    status: Literal["queued", "processing", "ready", "failed"] = "queued"
    pages: int | None = None
    pages_done: int = 0
    error: str = ""
    page_errors: dict[str, str] = {}
    paginated: bool = True
    title: str = ""


class Chunk(BaseModel):
    id: str
    doc_id: str
    type: str
    page: int | None
    element_ids: list[str]
    text: str

    @property
    def key(self) -> str:
        """Parts of one table or visual share a key, so they count as one result."""
        return self.id if self.type == "text" else self.element_ids[0]
