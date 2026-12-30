import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, Field

from app.models import Table
from extraction.tables import find_cell, grid

SCALES = {"": Decimal(1), "thousand": Decimal(10**3), "million": Decimal(10**6), "billion": Decimal(10**9)}
_NUMBER = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?")
_CURRENCY = re.compile(r"(?:US|USD|EUR|GBP)?\s*[$€£]\s*|\b(?:USD|EUR|GBP)\s*", re.IGNORECASE)
# Rows a table-wide "in millions" does not apply to.
_UNSCALED = re.compile(r"per share|\beps\b|\bshares?\b|percent|%|\bratio\b|\bmargin\b|employees|headcount", re.IGNORECASE)


class CellRef(BaseModel):
    evidence: int = Field(description="Number of the evidence item that is a table")
    row: int = Field(description="Row number from rN")
    col: int = Field(description="Column number from cN")


class Calculation(BaseModel):
    id: str = Field(description="calc1, calc2, ...; used as {calc1} in the answer")
    operation: Literal["sum", "difference", "ratio", "percent_change", "percent_of", "average"]
    operands: list[CellRef] = Field(description=(
        "Cells in order. difference: first minus second. percent_change: old value, then new value. "
        "percent_of: part, then whole; use it for every margin, share or rate, such as operating margin. "
        "ratio: first divided by second; only for answers of the form 'N times'."))


class CalcResult(BaseModel):
    id: str
    operation: str
    inputs: list[str] = []
    value: Decimal | None = None
    display: str = ""
    verified: bool = False
    reason: str = ""


def parse_number(text: str) -> Decimal | None:
    """Parse a printed number. Anything ambiguous, such as a footnote mark, gives None."""
    text = _CURRENCY.sub("", text.replace("−", "-").replace("–", "-").strip().strip("*"))  # "*" marks significance
    negative = False
    if match := re.fullmatch(r"\((.+?)\)\s*%?", text):
        negative, text = True, match.group(1)
    text = text.removesuffix("%").strip()
    if text.startswith("-"):
        negative, text = not negative, text[1:].strip()
    text = _CURRENCY.sub("", text)
    if not text or not _NUMBER.fullmatch(text):
        return None
    value = Decimal(text.replace(",", ""))
    return -value if negative else value


def _format(value: Decimal, places: int | None = None) -> str:
    if places is not None:
        value = value.quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)
    text = f"{value:,f}"
    return text.rstrip("0").rstrip(".") if "." in text and places is None else text


def compute(calculation: Calculation, tables: dict[int, Table]) -> CalcResult:
    """Compute from stored cells. `tables` maps evidence numbers to tables."""
    result = CalcResult(id=calculation.id, operation=calculation.operation)

    def unverified(reason: str) -> CalcResult:
        return result.model_copy(update={"reason": reason})

    operation, count = calculation.operation, len(calculation.operands)
    if not count or (operation not in ("sum", "average") and count != 2):
        return unverified("Wrong number of values for this calculation.")

    values, units, percents = [], [], []
    for ref in calculation.operands:
        table = tables.get(ref.evidence)
        cell = find_cell(table, ref.row, ref.col) if table else None
        if cell is None or cell.header:
            return unverified(f"Row {ref.row}, column {ref.col} of evidence {ref.evidence} is not a data cell.")
        value = parse_number(cell.text)
        if value is None:
            return unverified(f"The cell '{cell.text}' is not a plain number.")
        rows = grid(table)
        labels = rows[ref.row][0] + " " + " ".join(c.text for c in table.cells
                                                   if c.header and c.col <= ref.col < c.col + c.col_span)
        percent = "%" in cell.text
        values.append(value)
        percents.append(percent)
        units.append("" if percent or _UNSCALED.search(labels) else table.unit)
        result.inputs.append(f"{rows[ref.row][0]}: {cell.text}")

    if len(set(percents)) > 1:
        return unverified("Percentages and amounts cannot be combined.")
    unit = units[0]
    if len(set(units)) > 1:
        values = [value * SCALES[u] for value, u in zip(values, units)]
        unit = ""
    suffix = "%" if percents[0] else f" {unit}" if unit else ""

    if operation == "sum":
        value = sum(values, Decimal(0))
        display = _format(value) + suffix
    elif operation == "average":
        value = sum(values, Decimal(0)) / count
        display = _format(value, 2) + suffix
    elif operation == "difference":
        value = values[0] - values[1]
        display = _format(value) + (" percentage points" if percents[0] else suffix)
    else:
        base = values[0] if operation == "percent_change" else values[1]
        if base == 0:
            return unverified("Division by zero.")
        if operation == "ratio":
            value = values[0] / base
            display = _format(value, 2)
        elif operation == "percent_of":
            value = values[0] / base * 100
            display = _format(value, 1) + "%"
        else:
            if base < 0:
                return unverified("A percentage change from a negative value is not meaningful.")
            value = (values[1] - base) / base * 100
            display = _format(value, 1) + "%"
    return result.model_copy(update={"value": value, "display": display, "verified": True})
