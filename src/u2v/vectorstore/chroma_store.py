"""Optional ChromaDB vector store adapter implementing the VectorStore protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from u2v.models import SearchResult, SemanticChunk


class ChromaVectorStore:
    """ChromaDB persistent adapter (requires optional `.[chromadb]` extra)."""

    def __init__(
        self,
        *,
        collection_name: str = "enterprise_docs",
        persist_directory: Path | str = "./.u2v_state/chroma",
    ) -> None:
        try:
            import chromadb  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ChromaDB backend selected, but `chromadb` is not installed. "
                "Run `pip install -e '.[chromadb]'`."
            ) from exc

        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(persist_directory))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def ensure_collection(self, vector_size: int) -> None:
        _ = vector_size

    def upsert_chunks(
        self, chunks: Sequence[SemanticChunk], vectors: Sequence[list[float]]
    ) -> int:
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=[list(v) for v in vectors],
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "source_path": c.source_path,
                    "relative_path": c.relative_path,
                    "doc_type": c.doc_type.value,
                    "doc_hash": c.doc_hash,
                    "chunk_hash": c.chunk_hash,
                    "chunk_index": c.chunk_index,
                    "section_path": c.section_path,
                    "page_numbers": ",".join(str(p) for p in c.page_numbers),
                    "token_estimate": c.token_estimate,
                    "pii_redacted_count": c.pii_redacted_count,
                    "title": c.title,
                    "ingested_at": c.ingested_at,
                }
                for c in chunks
            ],
        )
        return len(chunks)

    def delete_by_doc_id(self, doc_id: str) -> None:
        self._collection.delete(where={"doc_id": doc_id})

    def delete_by_chunk_ids(self, chunk_ids: Sequence[str]) -> None:
        if chunk_ids:
            self._collection.delete(ids=list(chunk_ids))

    def get_vectors_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, list[float]]:
        if not chunk_ids:
            return {}
        res = self._collection.get(ids=list(chunk_ids), include=["embeddings"])
        out: dict[str, list[float]] = {}
        ids = res.get("ids") or []
        embeddings = res.get("embeddings") or []
        for cid, emb in zip(ids, embeddings):
            if emb is not None:
                out[cid] = list(emb)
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
        where: dict[str, Any] | None = None
        clauses: list[dict[str, Any]] = []
        if doc_type:
            clauses.append({"doc_type": doc_type})
        if doc_id:
            clauses.append({"doc_id": doc_id})
        if len(clauses) == 1:
            where = clauses[0]
        elif len(clauses) > 1:
            where = {"$and": clauses}

        res = self._collection.query(
            query_embeddings=[query_vector],
            n_results=top_k * 2 if relative_path_prefix else top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[SearchResult] = []
        for cid, doc_text, meta, dist in zip(ids, docs, metas, dists):
            rel_path = str(meta.get("relative_path", ""))
            if relative_path_prefix and not rel_path.startswith(relative_path_prefix):
                continue
            pages_raw = str(meta.get("page_numbers", ""))
            pages = [int(p) for p in pages_raw.split(",") if p.strip().isdigit()]
            results.append(
                SearchResult(
                    chunk_id=cid,
                    score=round(1.0 - float(dist), 4),
                    text=doc_text or "",
                    doc_id=str(meta.get("doc_id", "")),
                    relative_path=rel_path,
                    doc_type=str(meta.get("doc_type", "")),
                    title=str(meta.get("title", "")),
                    section_path=str(meta.get("section_path", "Root")),
                    page_numbers=pages,
                    pii_redacted_count=int(meta.get("pii_redacted_count", 0)),
                    chunk_hash=str(meta.get("chunk_hash", "")),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def collection_stats(self) -> dict[str, Any]:
        return {
            "backend": "chromadb",
            "collection": self.collection_name,
            "points_count": self._collection.count(),
        }

    def close(self) -> None:
        return None
