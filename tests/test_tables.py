import pytest

from app.models import Cell, Table
from extraction.tables import chunks, find_cell, find_unit, grid, to_text


def make_table(rows, unit="", header_rows=1):
    cells = [Cell(row=r, col=c, text=text, header=r < header_rows)
             for r, row in enumerate(rows) for c, text in enumerate(row)]
    return Table(n_rows=len(rows), n_cols=len(rows[0]), cells=cells, unit=unit)


@pytest.mark.parametrize("text, unit", [
    ("Table 1: Income (in millions of USD)", "million"), ("All figures in US$ thousands", "thousand"),
    ("(USD billion, except per share data)", "billion"), ("Revenue $000", "thousand"),
    ("Revenue rose by 3 million", ""), ("In 2023 million-dollar deals grew", ""), ("", ""),
])
def test_find_unit(text, unit):
    assert find_unit(text) == unit


def test_merged_cells_cover_their_span():
    table = Table(n_rows=2, n_cols=3, cells=[
        Cell(row=0, col=0, text="Year", header=True), Cell(row=0, col=1, text="Revenue", col_span=2, header=True),
        Cell(row=1, col=0, text="2023"), Cell(row=1, col=1, text="10"), Cell(row=1, col=2, text="20")])
    assert grid(table) == [["Year", "Revenue", "Revenue"], ["2023", "10", "20"]]
    assert find_cell(table, 0, 2).text == "Revenue"
    assert find_cell(table, 5, 0) is None


def test_to_text_has_coordinates_and_unit():
    text = to_text(make_table([["", "2023"], ["Revenue", "4,200"]], "million"))
    assert "in millions" in text
    assert "r1: c0=Revenue | c1=4,200" in text


def test_long_table_repeats_headers():
    parts = chunks(make_table([["Item", "Value"]] + [[f"i{n}", str(n)] for n in range(45)]))
    assert len(parts) == 3
    assert all(part.startswith("Item | Value") for part in parts)
    assert "i44 | 44" in parts[2]
