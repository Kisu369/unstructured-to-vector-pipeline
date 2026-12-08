"""Local ONNX FastEmbed provider (zero external API keys required)."""

from __future__ import annotations

from typing import Sequence


class FastEmbedProvider:
    """Runs quantized ONNX embeddings locally via FastEmbed."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._model = None
        self._dims: int | None = None

    def _ensure_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self._model_name)
        return self._model

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        if self._dims is None:
            probe = self.embed_query("dimension probe")
            self._dims = len(probe)
        return self._dims

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_model()
        vectors = list(model.embed(list(texts), batch_size=self._batch_size))
        result = [vec.tolist() for vec in vectors]
        if result and self._dims is None:
            self._dims = len(result[0])
        return result

    def embed_query(self, text: str) -> list[float]:
        model = self._ensure_model()
        if hasattr(model, "query_embed"):
            vec = next(iter(model.query_embed(text)))
        else:
            vec = next(iter(model.embed([text])))
        out = vec.tolist()
        if self._dims is None:
            self._dims = len(out)
        return out
