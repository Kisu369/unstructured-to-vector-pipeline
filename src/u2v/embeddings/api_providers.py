"""Cloud API (OpenAI, Gemini) and optional SentenceTransformers embedding providers."""

from __future__ import annotations

import os
import time
from typing import Sequence

import httpx


class OpenAIEmbedder:
    """Batched OpenAI Embeddings API client with retry handling."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_name: str = "text-embedding-3-small",
        batch_size: int = 64,
        timeout: float = 30.0,
    ) -> None:
        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "OpenAI embedder selected, but neither U2V_OPENAI_API_KEY nor OPENAI_API_KEY is set."
            )
        self._api_key = resolved_key
        self._model_name = model_name
        self._batch_size = batch_size
        self._timeout = timeout
        self._dims = 1536 if "small" in model_name else 3072

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dims

    def _request_batch(self, batch: list[str]) -> list[list[float]]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self._model_name, "input": batch}
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = httpx.post(
                    "https://api.openai.com/v1/embeddings",
                    headers=headers,
                    json=payload,
                    timeout=self._timeout,
                )
                resp.raise_for_status()
                data = resp.json()["data"]
                data.sort(key=lambda item: item["index"])
                vectors = [item["embedding"] for item in data]
                if vectors:
                    self._dims = len(vectors[0])
                return vectors
            except Exception as exc:
                last_exc = exc
                time.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"OpenAI embedding request failed: {last_exc}") from last_exc

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vecs: list[list[float]] = []
        items = list(texts)
        for i in range(0, len(items), self._batch_size):
            all_vecs.extend(self._request_batch(items[i : i + self._batch_size]))
        return all_vecs

    def embed_query(self, text: str) -> list[float]:
        return self._request_batch([text])[0]


class GeminiEmbedder:
    """Batched Google Gemini Embeddings API client via REST."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_name: str = "text-embedding-004",
        batch_size: int = 32,
        timeout: float = 30.0,
    ) -> None:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "Gemini embedder selected, but neither U2V_GEMINI_API_KEY nor GEMINI_API_KEY is set."
            )
        self._api_key = resolved_key
        self._model_name = model_name
        self._batch_size = batch_size
        self._timeout = timeout
        self._dims = 768

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dims

    def _embed_single(self, text: str, task_type: str) -> list[float]:
        model_path = (
            self._model_name
            if self._model_name.startswith("models/")
            else f"models/{self._model_name}"
        )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/{model_path}:embedContent"
            f"?key={self._api_key}"
        )
        payload = {
            "model": model_path,
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
        }
        resp = httpx.post(url, json=payload, timeout=self._timeout)
        resp.raise_for_status()
        vec = resp.json()["embedding"]["values"]
        self._dims = len(vec)
        return vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model_path = (
            self._model_name
            if self._model_name.startswith("models/")
            else f"models/{self._model_name}"
        )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/{model_path}:batchEmbedContents"
            f"?key={self._api_key}"
        )
        all_vecs: list[list[float]] = []
        items = list(texts)
        for i in range(0, len(items), self._batch_size):
            batch = items[i : i + self._batch_size]
            requests = [
                {
                    "model": model_path,
                    "content": {"parts": [{"text": t}]},
                    "taskType": "RETRIEVAL_DOCUMENT",
                }
                for t in batch
            ]
            resp = httpx.post(url, json={"requests": requests}, timeout=self._timeout)
            resp.raise_for_status()
            vecs = [e["values"] for e in resp.json()["embeddings"]]
            if vecs:
                self._dims = len(vecs[0])
            all_vecs.extend(vecs)
        return all_vecs

    def embed_query(self, text: str) -> list[float]:
        return self._embed_single(text, "RETRIEVAL_QUERY")


class SentenceTransformerProvider:
    """Optional HuggingFace SentenceTransformers provider."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._model = None
        self._dims: int | None = None

    def _ensure_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Run `pip install -e '.[sentence-transformers]'`."
                ) from exc
            self._model = SentenceTransformer(self._model_name)
        return self._model

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        model = self._ensure_model()
        return int(model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_model()
        arr = model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return arr.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
