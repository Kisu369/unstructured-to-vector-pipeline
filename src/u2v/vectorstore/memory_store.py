"""Pure-NumPy in-memory vector store implementing the VectorStore protocol."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from u2v.models import SearchResult, SemanticChunk


@dataclass
class _StoredPoint:
    chunk_id: str
    vector: np.ndarray
    payload: dict[str, Any]


class InMemoryVectorStore:
    """Thread-safe cosine similarity vector store for fast tests and lightweight runs."""

    def __init__(self, collection_name: str = "enterprise_docs") -> None:
        self.collection_name = collection_name
        self._vector_size: int | None = None
        self._points: dict[str, _StoredPoint] = {}
        self._lock = threading.RLock()

    def ensure_collection(self, vector_size: int) -> None:
        with self._lock:
            if self._vector_size is None:
                self._vector_size = vector_size
            elif self._vector_size != vector_size:
                raise ValueError(
                    f"Vector dimension mismatch: collection expects {self._vector_size}, got {vector_size}"
                )

    def upsert_chunks(
        self, chunks: Sequence[SemanticChunk], vectors: Sequence[list[float]]
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        if not chunks:
            return 0
        self.ensure_collection(len(vectors[0]))
        with self._lock:
            for chunk, vec in zip(chunks, vectors):
                arr = np.asarray(vec, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 0.0:
                    arr = arr / norm
                self._points[chunk.chunk_id] = _StoredPoint(
                    chunk_id=chunk.chunk_id,
                    vector=arr,
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "source_path": chunk.source_path,
                        "relative_path": chunk.relative_path,
                        "doc_type": chunk.doc_type.value,
                        "doc_hash": chunk.doc_hash,
                        "chunk_hash": chunk.chunk_hash,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                        "section_path": chunk.section_path,
                        "page_numbers": chunk.page_numbers,
                        "token_estimate": chunk.token_estimate,
                        "pii_redacted_count": chunk.pii_redacted_count,
                        "title": chunk.title,
                        "ingested_at": chunk.ingested_at,
                    },
                )
        return len(chunks)

    def delete_by_doc_id(self, doc_id: str) -> None:
        with self._lock:
            to_delete = [
                cid for cid, pt in self._points.items() if pt.payload.get("doc_id") == doc_id
            ]
            for cid in to_delete:
                self._points.pop(cid, None)

    def delete_by_chunk_ids(self, chunk_ids: Sequence[str]) -> None:
        with self._lock:
            for cid in chunk_ids:
                self._points.pop(cid, None)

    def get_vectors_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, list[float]]:
        with self._lock:
            return {
                cid: self._points[cid].vector.tolist()
                for cid in chunk_ids
                if cid in self._points
            }

    def search(
        self,
        query_vector: list[float],
        *,
        top_k: int = 5,
        doc_type: str | None = None,
        doc_id: str | None = None,
        relative_path_prefix: str | None = None,
    ) -> list[SearchResult]:
        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0.0:
            q = q / q_norm

        with self._lock:
            scored: list[tuple[float, _StoredPoint]] = []
            for pt in self._points.values():
                p = pt.payload
                if doc_type and p.get("doc_type") != doc_type:
                    continue
                if doc_id and p.get("doc_id") != doc_id:
                    continue
                if relative_path_prefix and not str(p.get("relative_path", "")).startswith(
                    relative_path_prefix
                ):
                    continue
                score = float(np.dot(q, pt.vector))
                scored.append((score, pt))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[SearchResult] = []
        for score, pt in scored[:top_k]:
            p = pt.payload
            results.append(
                SearchResult(
                    chunk_id=pt.chunk_id,
                    score=round(score, 4),
                    text=p["text"],
                    doc_id=p["doc_id"],
                    relative_path=p["relative_path"],
                    doc_type=p["doc_type"],
                    title=p.get("title", ""),
                    section_path=p.get("section_path", "Root"),
                    page_numbers=list(p.get("page_numbers", [])),
                    pii_redacted_count=int(p.get("pii_redacted_count", 0)),
                    chunk_hash=p.get("chunk_hash", ""),
                )
            )
        return results

    def collection_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "memory",
                "collection": self.collection_name,
                "points_count": len(self._points),
                "vector_size": self._vector_size,
            }

    def close(self) -> None:
        return None
