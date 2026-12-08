"""Vector store interfaces and backend factory."""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from u2v.config import PipelineSettings
from u2v.models import SearchResult, SemanticChunk


class VectorStore(Protocol):
    """Protocol implemented by vector database backends (Qdrant, ChromaDB, Memory)."""

    def ensure_collection(self, vector_size: int) -> None: ...

    def upsert_chunks(
        self, chunks: Sequence[SemanticChunk], vectors: Sequence[list[float]]
    ) -> int: ...

    def delete_by_doc_id(self, doc_id: str) -> None: ...

    def delete_by_chunk_ids(self, chunk_ids: Sequence[str]) -> None: ...

    def get_vectors_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, list[float]]: ...

    def search(
        self,
        query_vector: list[float],
        *,
        top_k: int = 5,
        doc_type: str | None = None,
        doc_id: str | None = None,
        relative_path_prefix: str | None = None,
    ) -> list[SearchResult]: ...

    def collection_stats(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


def build_vector_store(settings: PipelineSettings) -> VectorStore:
    """Instantiate configured vector store backend."""
    backend = settings.vector_backend
    if backend == "qdrant":
        from u2v.vectorstore.qdrant_store import QdrantVectorStore

        return QdrantVectorStore(
            collection_name=settings.collection_name,
            path=settings.qdrant_path if not settings.qdrant_url else None,
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )
    if backend == "memory":
        from u2v.vectorstore.memory_store import InMemoryVectorStore

        return InMemoryVectorStore(collection_name=settings.collection_name)
    if backend == "chromadb":
        from u2v.vectorstore.chroma_store import ChromaVectorStore

        return ChromaVectorStore(
            collection_name=settings.collection_name,
            persist_directory=settings.chroma_path,
        )

    raise ValueError(f"Unsupported vector backend: {backend!r}")
