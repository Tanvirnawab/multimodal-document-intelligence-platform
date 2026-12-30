import io

import pymupdf
import pytest
from PIL import Image, ImageChops

from parsers import pages


def page_pdf(tmp_path, rotation=0, cropbox=None):
    path = tmp_path / f"{rotation}-{bool(cropbox)}.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=600)
        page.insert_text((100, 200), "TARGET", fontsize=20)
        if cropbox:
            page.set_cropbox(pymupdf.Rect(cropbox))
        page.set_rotation(rotation)
        pdf.save(path)
    with pymupdf.open(path) as pdf:
        page = pdf[0]
        box = page.search_for("TARGET")[0] * page.rotation_matrix
        return path, tuple(box.normalize())


@pytest.mark.parametrize("rotation, cropbox", [(0, None), (90, None), (0, (50, 100, 350, 500)), (270, (50, 100, 350, 500))])
def test_highlight_covers_the_text_and_nothing_else(tmp_path, rotation, cropbox):
    path, box = page_pdf(tmp_path, rotation, cropbox)
    plain = Image.open(io.BytesIO(pages.render_page(path, 1, dpi=144)))
    marked = Image.open(io.BytesIO(pages.render_page(path, 1, [box], dpi=144)))
    box = [value * 2 for value in box]  # 144 dpi is two pixels per point
    changed = ImageChops.difference(plain, marked).getbbox()
    assert changed == pytest.approx(box, abs=4)
    ink = plain.convert("L").point(lambda value: 255 if value < 128 else 0).getbbox()
    assert box[0] - 1 <= ink[0] and box[1] - 1 <= ink[1] and ink[2] <= box[2] + 1 and ink[3] <= box[3] + 1


def test_unknown_page(tmp_path):
    path, _ = page_pdf(tmp_path)
    for number in (0, 2):
        with pytest.raises(IndexError):
            pages.render_page(path, number)


def test_docx_without_libreoffice(tmp_path, monkeypatch):
    monkeypatch.setattr(pages.shutil, "which", lambda name: None)
    assert pages.docx_to_pdf(tmp_path / "a.docx", tmp_path / "a.pdf") is None


def test_multi_frame_image_becomes_pages(tmp_path):
    frames = [Image.new("RGBA", (300, 200), color) for color in ("red", "blue")]
    frames[0].save(tmp_path / "source", "TIFF", save_all=True, append_images=frames[1:])
    with pymupdf.open(pages.viewable_pdf(tmp_path, "image")) as pdf:
        assert pdf.page_count == 2


def test_crop(tmp_path):
    path, box = page_pdf(tmp_path)
    with pymupdf.open(path) as pdf:
        assert pages.crop(pdf[0], box, tmp_path / "crop.png", dpi=72)
        assert not pages.crop(pdf[0], (10, 10, 11, 11), tmp_path / "tiny.png", dpi=72)
    assert Image.open(tmp_path / "crop.png").width == pytest.approx(box[2] - box[0] + 8, abs=2)
