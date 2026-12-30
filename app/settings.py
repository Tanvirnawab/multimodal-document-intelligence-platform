from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Fields without a default get it from configs/default.env. The second file wins, and the environment beats both."""
    model_config = SettingsConfigDict(env_file=(ROOT / "configs" / "default.env", ROOT / ".env"), extra="ignore")

    data_dir: Path = ROOT / "data"
    qdrant_url: str = ""  # empty means embedded Qdrant inside data_dir
    api_access_key: str = ""

    max_upload_mb: int
    max_unpacked_mb: int
    max_pages: int

    llm_provider: str
    llm_model: str
    llm_fallback_model: str
    google_api_key: str = ""
    max_input_tokens: int
    llm_cache: bool = False  # evaluation only: cached answers outlive deleted documents

    text_model: str
    image_model: str
    reranker_model: str
