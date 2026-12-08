"""Embedding provider interfaces and factory."""

from __future__ import annotations

from typing import Protocol, Sequence

from u2v.config import PipelineSettings


class Embedder(Protocol):
    """Protocol implemented by local and API embedding providers."""

    @property
    def dimensions(self) -> int: ...

    @property
    def model_name(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def build_embedder(settings: PipelineSettings) -> Embedder:
    """Instantiate the configured embedding provider."""
    provider = settings.embedder_provider
    if provider == "fastembed":
        from u2v.embeddings.fastembed_provider import FastEmbedProvider

        return FastEmbedProvider(
            model_name=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
        )
    if provider == "sentence-transformers":
        from u2v.embeddings.api_providers import SentenceTransformerProvider

        return SentenceTransformerProvider(
            model_name=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
        )
    if provider == "openai":
        from u2v.embeddings.api_providers import OpenAIEmbedder

        return OpenAIEmbedder(
            api_key=settings.openai_api_key,
            model_name=settings.embedding_model
            if settings.embedding_model != "BAAI/bge-small-en-v1.5"
            else "text-embedding-3-small",
            batch_size=settings.embedding_batch_size,
        )
    if provider == "gemini":
        from u2v.embeddings.api_providers import GeminiEmbedder

        return GeminiEmbedder(
            api_key=settings.gemini_api_key,
            model_name=settings.embedding_model
            if settings.embedding_model != "BAAI/bge-small-en-v1.5"
            else "text-embedding-004",
            batch_size=settings.embedding_batch_size,
        )
    if provider == "deterministic":
        from u2v.embeddings.deterministic import DeterministicEmbedder

        return DeterministicEmbedder(dimensions=settings.embedding_dimensions)

    raise ValueError(f"Unsupported embedder provider: {provider!r}")
