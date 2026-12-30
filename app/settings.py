from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    data_dir: Path = ROOT / "data"
    qdrant_url: str = ""  # empty means embedded Qdrant inside data_dir
    api_access_key: str = ""

    max_upload_mb: int = 100
    max_unpacked_mb: int = 500
    max_pages: int = 500

    llm_provider: str = "google_genai"  # any provider supported by LangChain's init_chat_model
    llm_model: str = "gemini-3.8-flash"
    llm_fallback_model: str = "gemini-3.5-flash-lite"
    google_api_key: str = ""
    max_input_tokens: int = 100_000
    llm_cache: bool = False  # evaluation only: cached answers outlive deleted documents

    text_model: str = "BAAI/bge-small-en-v1.5"
    image_model: str = "clip-ViT-B-32"
    reranker_model: str = "BAAI/bge-reranker-base"
    tesseract_cmd: str = "tesseract"
