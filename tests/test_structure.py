import pytest

from extraction.structure import SectionTracker, find_labels, parse_label


@pytest.mark.parametrize("caption, label", [
    ("Table 12: Revenue", "table 12"), ("Fig. 3a Growth", "figure 3a"), ("FIGURE 2.1 – Map", "figure 2.1"),
    ("Table IV. Results", "table iv"), ("Table A-4a. Dispersion", "table a-4a"), ("Table A-1. Income", "table a-1"), ("Revenue in Table 4", ""), ("Notable 5 items", ""), ("", ""),
])
def test_parse_label(caption, label):
    assert parse_label(caption) == label


def test_find_labels_in_question():
    assert find_labels("Compare Table 12 with figure 3.") == ["table 12", "figure 3"]
    assert find_labels("Is the table in dollars?") == []


def test_sections_nest_and_close():
    sections = SectionTracker()
    sections.heading("1 Results")
    sections.heading("1.1 Revenue")
    assert sections.path == ["1 Results", "1.1 Revenue"]
    sections.heading("1.2 Costs")
    assert sections.path == ["1 Results", "1.2 Costs"]
    sections.heading("2 Outlook")
    assert sections.path == ["2 Outlook"]


def test_unnumbered_and_year_headings_use_given_level():
    sections = SectionTracker()
    sections.heading("Results", 1)
    sections.heading("2023 in review", 2)
    assert sections.path == ["Results", "2023 in review"]
