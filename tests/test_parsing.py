import shutil

import pymupdf
import pytest

from app.models import VISUAL_TYPES
from evaluation.make_docs import COMPANIES, build_pdf, facts, scan, tables
from extraction.tables import grid
from ocr.engine import needs_ocr
from parsers.document import DocumentParser, _Reader
from tests.test_tables import make_table


def test_scan_detection(make_pdf):
    with pymupdf.open(stream=make_pdf("A normal page with plenty of embedded text on it.")) as pdf:
        assert not needs_ocr(pdf[0])
    with pymupdf.open(stream=scan(make_pdf("A normal page with plenty of embedded text on it."))) as pdf:
        assert needs_ocr(pdf[0])
    with pymupdf.open() as pdf:
        assert not needs_ocr(pdf.new_page())  # blank


def test_failed_page_is_reported_and_the_rest_is_kept(tmp_path, make_pdf, monkeypatch):
    (tmp_path / "source").write_bytes(make_pdf(*["Enough embedded text to skip character recognition"] * 3))
    read = []

    def convert(self, source, name, scanned, pages):
        if pages[0] <= 2 <= pages[1]:
            raise ValueError("page 2 is damaged")
        read.append(pages)

    monkeypatch.setattr(DocumentParser, "_convert", convert)
    monkeypatch.setattr("parsers.document._Reader.read", lambda *args: None)
    progress = []
    _, errors = DocumentParser().parse("d", tmp_path / "source", tmp_path, True, lambda *a: progress.append(a))
    assert errors == {"2": "page 2 is damaged"}
    assert read == [(1, 1), (3, 3)] and progress == [(3, 3)]


def test_unreadable_document_fails(tmp_path, make_pdf, monkeypatch):
    (tmp_path / "source").write_bytes(make_pdf("a"))
    monkeypatch.setattr(DocumentParser, "_convert", lambda *a: (_ for _ in ()).throw(ValueError("broken")))
    with pytest.raises(ValueError, match="No page could be read.*broken"):
        DocumentParser().parse("d", tmp_path / "source", tmp_path, True, lambda *a: None)


def assemble(tmp_path, *items):
    """Run caption matching on (type, text) items of one page. Tables and visuals have no caption yet."""
    reader = _Reader("d", tmp_path)
    for kind, text in items:
        table = make_table([["a", "b"], ["c", "1"]]) if kind == "table" else None
        reader._add(kind, 1, (0, 0, 9, 9), text=text, table=table)
    return reader.finish()


def test_caption_merged_into_the_paragraph_above_is_found(tmp_path):
    prose = "The board reviewed staffing before the year ended."
    text, table = assemble(tmp_path, ("text", f"{prose} Table 1: Sales (in millions of euros)"), ("table", ""))
    assert (table.label, table.caption) == ("table 1", "Table 1: Sales (in millions of euros)")
    assert prose in text.text


def test_mention_of_another_table_is_not_a_caption(tmp_path):
    for prose in ("See Table 1: it lists sales. Costs follow below.", "Costs fell, as Table 2 shows.", "Compare Figure 3: Sales"):
        table = assemble(tmp_path, ("text", prose), ("table", ""))[-1]
        assert (table.label, table.caption) == ("", "")


def test_label_title_and_subtitle_above_the_table(tmp_path):
    elements = assemble(
        tmp_path, ("heading", "1 Results"), ("text", "Some prose."), ("heading", "Table A-1."),
        ("heading", "People by coverage"), ("text", "(Numbers in thousands. Margins of error in thousands.)"),
        ("table", ""), ("text", "Prose after the table."))
    table = next(e for e in elements if e.type == "table")
    assert (table.label, table.caption) == ("table a-1", "Table A-1. People by coverage")
    assert table.table.unit == "thousand"
    assert table.section == elements[-1].section == ["1 Results"], "a caption is not a section"
    assert "People by coverage" not in [e.text for e in elements]


def test_captions_below_figures_are_not_shifted(tmp_path):
    elements = assemble(tmp_path, ("chart", "10 20"), ("text", "Figure 1: Orders"), ("chart", "30 40"),
                        ("text", "Figure 2: Customers"), ("image", "50"), ("text", "Plain text"))
    assert [e.caption for e in elements if e.type != "text"] == ["Figure 1: Orders", "Figure 2: Customers", ""]


def test_caption_inside_the_crop_is_used(tmp_path):
    chart, = assemble(tmp_path, ("chart", "Figure 4. Percentage of children without coverage 5.4 5.8"))
    assert chart.label == "figure 4"


def test_prose_that_mentions_a_table_is_not_a_caption(tmp_path):
    elements = assemble(tmp_path, ("text", "Table 3 shows that costs fell."), ("text", "They fell again."), ("table", ""))
    assert elements[-1].caption == ""
    assert len(elements) == 3


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    """A report whose first page is scanned and whose other pages are digital, parsed with the real models."""
    folder = tmp_path_factory.mktemp("mixed")
    company = COMPANIES["tuning"][0]
    data, places = build_pdf(company, facts(company))
    with pymupdf.open(stream=scan(data)) as scanned, pymupdf.open(stream=data) as digital:
        digital.delete_page(0)
        digital.insert_pdf(scanned, from_page=0, to_page=0, start_at=0)
        digital.save(folder / "source")
    elements, errors = DocumentParser().parse("d", folder / "source", folder, True, lambda *a: None)
    yield company, places, elements, errors, folder
    shutil.rmtree(folder, ignore_errors=True)


@pytest.mark.models
def test_mixed_document_keeps_pages_and_sections(mixed):
    _, places, elements, errors, _ = mixed
    assert errors == {}
    about = next(e for e in elements if "headquartered in Reykjavik" in e.text)
    risk = next(e for e in elements if "drilling permit delays" in e.text)
    assert (about.page, risk.page) == (places["about"], places["risk"])
    assert "Risk and audit" in risk.section[-1]
    assert about.bbox[1] < 250, "a box near the top of the page has a small y"


@pytest.mark.models
def test_tables_match_cell_by_cell(mixed):
    company, places, elements, _, _ = mixed
    found = {e.label: e for e in elements if e.type == "table"}
    for number, (caption, rows) in enumerate(tables(company, facts(company)), start=1):
        element = found[f"table {number}"]
        assert grid(element.table) == rows
        assert element.page == places[f"table{number}"]
    assert found["table 1"].table.unit == "million"
    assert found["table 3"].table.unit == ""


@pytest.mark.models
def test_charts_have_crops_captions_and_labels(mixed):
    _, places, elements, _, folder = mixed
    visuals = {e.label: e for e in elements if e.type in VISUAL_TYPES}
    assert {f"figure {n}" for n in range(1, 6)} <= set(visuals)
    orders = visuals["figure 1"]
    assert orders.type == "chart" and orders.page == places["figure1"]
    assert (folder / orders.crop).exists()
    # The OCR model sometimes misreads one small label ("Q3" as "ε0"). This text only helps search; answers use the image.
    assert sum(label in orders.text for label in ("Orders", "Q1", "Q2", "Q3", "Q4", "679", "937")) >= 5


@pytest.mark.models
def test_search_models_agree_with_their_settings():
    from app.settings import ROOT, Settings
    from embeddings.models import LocalEncoder, Reranker

    settings = Settings(_env_file=ROOT / "configs/default.env")
    encoder = LocalEncoder(settings)
    assert len(encoder.query("revenue")) == encoder.text_size
    assert len(encoder.image_query("a bar chart")) == encoder.image_size
    good, bad = Reranker(settings).score("Who runs Acme?", ["Mira Colton is chief executive of Acme.", "Weather was mild."])
    assert good > 0.8 > 0.2 > bad
