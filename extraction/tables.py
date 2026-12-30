import re

from app.models import Cell, Table

_SCALE = r"(thousand|million|billion)s?\b"
_UNIT = re.compile(rf"\bin\s+(?:[A-Za-z$€£.]+\s+){{0,2}}{_SCALE}|\([A-Za-z$€£.\s]*?{_SCALE}[^)]*\)", re.IGNORECASE)
_THOUSANDS = re.compile(r"[$€£'’]\s?000s?\b")


def find_unit(text: str) -> str:
    """The scale a table declares, e.g. "in millions of USD". Prose such as "rose 3 million" does not count."""
    if match := _UNIT.search(text):
        return (match.group(1) or match.group(2)).lower()
    return "thousand" if _THOUSANDS.search(text) else ""


def from_docling(data, caption: str = "", nearby: str = "") -> Table:
    cells = [
        Cell(row=c.start_row_offset_idx, col=c.start_col_offset_idx, text=c.text.strip(), header=c.column_header,
             row_span=c.end_row_offset_idx - c.start_row_offset_idx,
             col_span=c.end_col_offset_idx - c.start_col_offset_idx)
        for c in data.table_cells
    ]
    headers = " ".join(c.text for c in cells if c.header or (c.row == 0 and c.col == 0))
    unit = find_unit(caption) or find_unit(headers) or find_unit(nearby)
    return Table(n_rows=data.num_rows, n_cols=data.num_cols, cells=cells, unit=unit)


def find_cell(table: Table, row: int, col: int) -> Cell | None:
    """The cell covering a position, including merged cells."""
    return next((c for c in table.cells
                 if c.row <= row < c.row + c.row_span and c.col <= col < c.col + c.col_span), None)


def grid(table: Table) -> list[list[str]]:
    """Rows and columns with merged cells repeated in every position they cover."""
    rows = [[""] * table.n_cols for _ in range(table.n_rows)]
    for cell in table.cells:
        for row in range(cell.row, min(cell.row + cell.row_span, table.n_rows)):
            for col in range(cell.col, min(cell.col + cell.col_span, table.n_cols)):
                rows[row][col] = cell.text
    return rows


def to_text(table: Table) -> str:
    """Rows with explicit coordinates, so the model can point at cells."""
    lines = [f"All amounts in {table.unit}s unless stated otherwise."] if table.unit else []
    for number, row in enumerate(grid(table)):
        lines.append(f"r{number}: " + " | ".join(f"c{col}={text}" for col, text in enumerate(row)))
    return "\n".join(lines)


def chunks(table: Table, max_rows: int = 20) -> list[str]:
    """Plain text for search. Header rows are repeated in every part."""
    rows = [" | ".join(text for text in row if text) for row in grid(table)]
    header_rows = {c.row + offset for c in table.cells if c.header for offset in range(c.row_span)}
    header = [rows[i] for i in sorted(header_rows) if i < len(rows)]
    body = [text for i, text in enumerate(rows) if i not in header_rows]
    parts = [body[i:i + max_rows] for i in range(0, len(body), max_rows)] or [[]]
    return ["\n".join(header + part) for part in parts]
