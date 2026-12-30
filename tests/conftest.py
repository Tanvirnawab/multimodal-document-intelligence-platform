import pymupdf
import pytest

from app.services import Services
from app.settings import ROOT, Settings
from multimodal.llm import LLM
from tests.fakes import FakeEncoder, FakeModel, FakeParser, FakeReranker


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=ROOT / "configs/default.env", data_dir=tmp_path / "data", google_api_key="", api_access_key="")


@pytest.fixture
def make_pdf():
    def build(*pages: str, **save_options) -> bytes:
        with pymupdf.open() as pdf:
            for text in pages or ("Hello",):
                pdf.new_page().insert_text((72, 72), text)
            return pdf.tobytes(**save_options)

    return build


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def services(settings, model):
    services = Services(settings, FakeEncoder(), FakeReranker(), LLM(settings, lambda name: model), FakeParser())
    yield services
    services.qdrant.close()
