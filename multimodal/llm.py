import base64
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from app.settings import Settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)
RETRY_DELAYS = (2, 8, 30)


class ModelUnavailable(RuntimeError):
    """The message is safe to show to the user."""


class QuotaExhausted(ModelUnavailable):
    pass


def _status(error: BaseException | None) -> int | None:
    """HTTP status anywhere in the exception chain; providers name the attribute differently."""
    while error is not None:
        if "timeout" in type(error).__name__.lower():  # raised by the HTTP client, so there is no status
            return 504
        for name in ("status_code", "code", "http_status"):
            value = getattr(error, name, None)
            if isinstance(value, int):
                return value
        for status in (429, 500, 503, 504, 404, 401, 403, 400):
            if str(error).lstrip().startswith(str(status)) or f"Error {status}" in str(error):
                return status
        error = error.__cause__ or error.__context__
    return None


class LLM:
    def __init__(self, settings: Settings, model_factory=None):
        self.settings = settings
        self._factory = model_factory or self._create
        self._cache_dir = settings.data_dir / "llm_cache"
        self.last_model = ""

    def _create(self, name: str):
        options = {}
        if self.settings.llm_provider == "google_genai":  # other providers read their own environment variable
            if not self.settings.google_api_key:
                raise ModelUnavailable("No Gemini API key is set. Add GOOGLE_API_KEY to .env and restart the API.")
            options["api_key"] = self.settings.google_api_key
        return init_chat_model(name, model_provider=self.settings.llm_provider, max_retries=1, timeout=120, **options)

    def structured(self, prompt: str, schema: type[T], images: list[tuple[str, Path]] = ()) -> T:
        """Ask for output matching `schema`. Each image is sent after its label."""
        content: list[dict] = [{"type": "text", "text": prompt}]
        for label, path in images:
            data = base64.b64encode(Path(path).read_bytes()).decode()
            content += [{"type": "text", "text": label}, {"type": "image", "base64": data, "mime_type": "image/png"}]

        identity = [self.settings.llm_provider, self.settings.llm_model, schema.model_json_schema(), content]
        cached = self._cache_dir / (hashlib.sha256(json.dumps(identity).encode()).hexdigest() + ".json")
        if self.settings.llm_cache and cached.exists():
            return schema.model_validate_json(cached.read_text(encoding="utf-8"))

        result = self._call(content, schema)
        if self.settings.llm_cache:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            cached.write_text(result.model_dump_json(), encoding="utf-8")
        return result

    def _call(self, content: list[dict], schema: type[T]) -> T:
        quota = False
        names = [name for name in (self.settings.llm_model, self.settings.llm_fallback_model) if name]
        for name in names:
            model = self._factory(name).with_structured_output(schema)
            # Someone is waiting: a busy model gets one quick retry when there is another to try.
            for delay in (*(RETRY_DELAYS if name == names[-1] else RETRY_DELAYS[:1]), None):
                try:
                    result = model.invoke([HumanMessage(content)])
                    if result is None:
                        raise ValueError("The model returned no structured output.")
                    self.last_model = name
                    return result
                except Exception as error:  # providers raise unrelated types; the status decides what to do
                    status = _status(error)
                    log.warning("%s failed: status=%s type=%s", name, status, type(error).__name__)
                    if status in (400, 401, 403):
                        raise ModelUnavailable("The model provider rejected the request. Check the API key and model name.") from error
                    quota = status == 429
                    slow = status == 504 and name != names[-1]  # a timeout takes minutes; try the other model instead
                    if status == 404 or slow or delay is None or (quota and "perday" in str(error).lower()):
                        break
                    time.sleep(delay)
        if quota:
            raise QuotaExhausted("The model's usage limit has been reached. Try again later; daily limits reset at midnight Pacific time.")
        raise ModelUnavailable("The model is not responding. Try again in a few minutes.")
