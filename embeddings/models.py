import threading
from functools import cached_property
from pathlib import Path
from typing import Protocol

from PIL import Image

from app.settings import Settings

_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Encoder(Protocol):
    text_size: int
    image_size: int

    def text(self, texts: list[str]) -> list[list[float]]: ...
    def query(self, text: str) -> list[float]: ...
    def image(self, paths: list[Path]) -> list[list[float]]: ...
    def image_query(self, text: str) -> list[float]: ...


class LocalEncoder:
    """Sentence Transformers on CPU, loaded on first use."""

    text_size, image_size = 384, 512

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.RLock()  # the worker and requests share these models

    def _load(self, name: str):
        from sentence_transformers import SentenceTransformer  # slow import
        return SentenceTransformer(name, device="cpu")

    @cached_property
    def _text_model(self):
        return self._load(self.settings.text_model)

    @cached_property
    def _image_model(self):
        return self._load(self.settings.image_model)

    def _encode(self, model_name: str, items: list) -> list[list[float]]:
        if not items:
            return []
        with self._lock:
            model = getattr(self, model_name)
            return model.encode(items, normalize_embeddings=True, batch_size=16, show_progress_bar=False).tolist()

    def text(self, texts):
        return self._encode("_text_model", texts)

    def query(self, text):
        prefix = _QUERY_PREFIX if "bge" in self.settings.text_model.lower() else ""
        return self._encode("_text_model", [prefix + text])[0]

    def image(self, paths):
        return self._encode("_image_model", [Image.open(path).convert("RGB") for path in paths])

    def image_query(self, text):
        return self._encode("_image_model", [text])[0]


class Reranker:
    """Cross-encoder scores between 0 and 1."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()

    @cached_property
    def _model(self):
        import torch
        from sentence_transformers import CrossEncoder
        from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic
        model = CrossEncoder(self.settings.reranker_model, device="cpu", max_length=512)
        # 8-bit weights make this about 2.5 times faster on a CPU, and it is the slowest step of a search.
        model[0].model = quantize_dynamic(model[0].model, {torch.nn.Linear: per_channel_dynamic_qconfig})
        return model

    def score(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        with self._lock:
            pairs = [(question, text) for text in texts]
            # Small batches waste less time on padding.
            return [float(s) for s in self._model.predict(pairs, batch_size=4, show_progress_bar=False)]
