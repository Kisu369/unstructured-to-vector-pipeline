"""Qdrant vector store supporting embedded local disk storage and remote Qdrant servers."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Sequence

from qdrant_client import QdrantClient, models

from u2v.models import SearchResult, SemanticChunk


class QdrantVectorStore:
    """Idempotent Qdrant adapter with payload indexing and filtered cosine search."""

    def __init__(
        self,
        *,
        collection_name: str = "enterprise_docs",
        path: Path | str | None = "./.u2v_state/qdrant",
        url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.collection_name = collection_name
        self._lock = threading.RLock()
        self._is_local = url is None

        if url:
            self._client = QdrantClient(url=url, api_key=api_key)
        elif path is not None:
            Path(path).mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(path))
        else:
            self._client = QdrantClient(":memory:")

        self._ensured_dim: int | None = None

    def ensure_collection(self, vector_size: int) -> None:
        with self._lock:
            if self._ensured_dim == vector_size:
                return
            exists = self._client.collection_exists(self.collection_name)
            if not exists:
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
                if not self._is_local:
                    for field_name in ("doc_id", "doc_type", "relative_path", "section_path"):
                        try:
                            self._client.create_payload_index(
                                collection_name=self.collection_name,
                                field_name=field_name,
                                field_schema=models.PayloadSchemaType.KEYWORD,
                            )
                        except Exception:
                            pass
            else:
                info = self._client.get_collection(self.collection_name)
                vectors_cfg = info.config.params.vectors
                existing_size = getattr(vectors_cfg, "size", None)
                if existing_size is not None and int(existing_size) != vector_size:
                    raise ValueError(
                        f"Qdrant collection {self.collection_name!r} expects dim={existing_size}, "
                        f"but current embedder outputs dim={vector_size}."
                    )
            self._ensured_dim = vector_size

    def upsert_chunks(
        self, chunks: Sequence[SemanticChunk], vectors: Sequence[list[float]]
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        if not chunks:
            return 0

        self.ensure_collection(len(vectors[0]))
        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector=list(vector),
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
                    "pii_entities": chunk.pii_entities,
                    "title": chunk.title,
                    "ingested_at": chunk.ingested_at,
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]

        with self._lock:
            batch_size = 128
            for start in range(0, len(points), batch_size):
                self._client.upsert(
                    collection_name=self.collection_name,
                    points=points[start : start + batch_size],
                    wait=True,
                )
        return len(points)

    def delete_by_doc_id(self, doc_id: str) -> None:
        with self._lock:
            if not self._client.collection_exists(self.collection_name):
                return
            self._client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="doc_id",
                                match=models.MatchValue(value=doc_id),
                            )
                        ]
                    )
                ),
                wait=True,
            )

    def delete_by_chunk_ids(self, chunk_ids: Sequence[str]) -> None:
        if not chunk_ids:
            return
        with self._lock:
            if not self._client.collection_exists(self.collection_name):
                return
            self._client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(points=list(chunk_ids)),
                wait=True,
            )

    def get_vectors_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, list[float]]:
        if not chunk_ids:
            return {}
        with self._lock:
            if not self._client.collection_exists(self.collection_name):
                return {}
            records = self._client.retrieve(
                collection_name=self.collection_name,
                ids=list(chunk_ids),
                with_payload=False,
                with_vectors=True,
            )
        out: dict[str, list[float]] = {}
        for rec in records:
            vec = rec.vector
            if isinstance(vec, list):
                out[str(rec.id)] = [float(x) for x in vec]
        return out

    def search(
        self,
        query_vector: list[float],
        *,
        top_k: int = 5,
        doc_type: str | None = None,
        doc_id: str | None = None,
        relative_path_prefix: str | None = None,
    ) -> list[SearchResult]:
        with self._lock:
            if not self._client.collection_exists(self.collection_name):
                return []

            must_conditions: list[models.FieldCondition] = []
            if doc_type:
                must_conditions.append(
                    models.FieldCondition(
                        key="doc_type",
                        match=models.MatchValue(value=doc_type),
                    )
                )
            if doc_id:
                must_conditions.append(
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=doc_id),
                    )
                )

            query_filter = (
                models.Filter(must=must_conditions) if must_conditions else None
            )
            fetch_limit = top_k * 3 if relative_path_prefix else top_k

            response = self._client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=fetch_limit,
                with_payload=True,
            )

        results: list[SearchResult] = []
        for point in response.points:
            payload = point.payload or {}
            rel_path = str(payload.get("relative_path", ""))
            if relative_path_prefix and not rel_path.startswith(relative_path_prefix):
                continue
            results.append(
                SearchResult(
                    chunk_id=str(point.id),
                    score=round(float(point.score), 4),
                    text=str(payload.get("text", "")),
                    doc_id=str(payload.get("doc_id", "")),
                    relative_path=rel_path,
                    doc_type=str(payload.get("doc_type", "")),
                    title=str(payload.get("title", "")),
                    section_path=str(payload.get("section_path", "Root")),
                    page_numbers=[int(p) for p in payload.get("page_numbers", [])],
                    pii_redacted_count=int(payload.get("pii_redacted_count", 0)),
                    chunk_hash=str(payload.get("chunk_hash", "")),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def collection_stats(self) -> dict[str, Any]:
        with self._lock:
            if not self._client.collection_exists(self.collection_name):
                return {
                    "backend": "qdrant",
                    "collection": self.collection_name,
                    "points_count": 0,
                    "status": "uninitialized",
                }
            info = self._client.get_collection(self.collection_name)
            return {
                "backend": "qdrant",
                "collection": self.collection_name,
                "points_count": int(info.points_count or 0),
                "status": str(info.status),
                "mode": "local" if self._is_local else "remote",
            }

    def close(self) -> None:
        with self._lock:
            try:
                self._client.close()
            except Exception:
                pass
