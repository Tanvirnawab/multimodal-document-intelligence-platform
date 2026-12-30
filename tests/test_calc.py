from decimal import Decimal

import pytest

from generation.calc import Calculation, CellRef, compute, parse_number
from tests.test_tables import make_table

INCOME = make_table([
    ["", "2022", "2023"], ["Revenue", "$3,900", "$4,200"], ["Loss", "(50)", "10"], ["Other", "-", ""],
    ["Noted", "4,200(1)", "0"], ["Margin", "10.0%", "12.5%"], ["Earnings per share", "1.10", "1.35"],
], "million")
DETAIL = make_table([["", "2023"], ["Services", "500"]], "thousand")


def calc(operation, *cells):
    operands = [CellRef(evidence=e, row=r, col=c) for e, r, c in cells]
    return compute(Calculation(id="calc1", operation=operation, operands=operands), {1: INCOME, 2: DETAIL})


@pytest.mark.parametrize("text, value", [
    ("(1,234)", "-1234"), ("$4.2", "4.2"), ("12.5%", "12.5"), ("(3.1)%", "-3.1"), ("−7", "-7"), ("$ (50)", "-50"),
    ("($50)", "-50"), ("US$ 1,000,000", "1000000"), (".5", "0.5"), ("*–14.1", "-14.1"), ("4,200*", "4200"),
])
def test_parse_number(text, value):
    assert parse_number(text) == Decimal(value)


@pytest.mark.parametrize("text", ["", "-", "—", "n/a", "4,200(1)", "1,23", "2023 est", "$", "."])
def test_unclear_numbers_are_not_guessed(text):
    assert parse_number(text) is None


@pytest.mark.parametrize("operation, cells, display", [
    ("sum", [(1, 1, 1), (1, 1, 2)], "8,100 million"),
    ("difference", [(1, 1, 2), (1, 1, 1)], "300 million"),
    ("average", [(1, 1, 1), (1, 1, 2)], "4,050.00 million"),
    ("ratio", [(1, 1, 2), (1, 1, 1)], "1.08"),
    ("percent_change", [(1, 1, 1), (1, 1, 2)], "7.7%"),
    ("percent_of", [(1, 2, 2), (1, 1, 2)], "0.2%"),
    ("difference", [(1, 5, 2), (1, 5, 1)], "2.5 percentage points"),
    ("difference", [(1, 6, 2), (1, 6, 1)], "0.25"),
    ("sum", [(1, 1, 2), (2, 1, 1)], "4,200,500,000"),
])
def test_compute(operation, cells, display):
    result = calc(operation, *cells)
    assert result.verified, result.reason
    assert result.display == display


@pytest.mark.parametrize("operation, cells", [
    ("sum", [(1, 1, 1), (1, 3, 1)]), ("sum", [(1, 1, 1), (1, 3, 2)]), ("sum", [(1, 4, 1)]), ("sum", [(1, 0, 1)]),
    ("sum", [(1, 99, 1)]), ("sum", [(9, 1, 1)]), ("sum", []), ("ratio", [(1, 1, 1), (1, 4, 2)]),
    ("percent_change", [(1, 2, 1), (1, 2, 2)]), ("ratio", [(1, 1, 1)]), ("sum", [(1, 1, 1), (1, 5, 1)]),
])
def test_unusable_inputs_are_unverified(operation, cells):
    result = calc(operation, *cells)
    assert not result.verified
    assert result.reason and result.value is None
