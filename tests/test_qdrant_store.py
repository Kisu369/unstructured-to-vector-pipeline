"""Tests for QdrantVectorStore local persistence, payload filtering, and deletion."""

from __future__ import annotations

from pathlib import Path

from u2v.embeddings.deterministic import DeterministicEmbedder
from u2v.hashing import make_chunk_id, sha256_text
from u2v.models import DocumentType, SemanticChunk
from u2v.vectorstore.qdrant_store import QdrantVectorStore


def test_qdrant_local_disk_persistence_and_filtered_search(tmp_path: Path) -> None:
    qdrant_dir = tmp_path / "qdrant_disk"
    embedder = DeterministicEmbedder(dimensions=64)

    c1_text = "Qdrant payload indexes speed up filtered RAG vector retrieval."
    c2_text = "Employee onboarding covers healthcare enrollment and payroll tax setup."
    c1 = SemanticChunk(
        chunk_id=make_chunk_id("doc-a", 0, sha256_text(c1_text)),
        doc_id="doc-a",
        source_path="/repo/arch/spec.pdf",
        relative_path="arch/spec.pdf",
        doc_type=DocumentType.PDF,
        doc_hash="h1",
        chunk_hash=sha256_text(c1_text),
        chunk_index=0,
        text=c1_text,
        section_path="Vector Index",
        page_numbers=[1],
        token_estimate=12,
    )
    c2 = SemanticChunk(
        chunk_id=make_chunk_id("doc-b", 0, sha256_text(c2_text)),
        doc_id="doc-b",
        source_path="/repo/hr/onboarding.html",
        relative_path="hr/onboarding.html",
        doc_type=DocumentType.HTML,
        doc_hash="h2",
        chunk_hash=sha256_text(c2_text),
        chunk_index=0,
        text=c2_text,
        section_path="Benefits",
        page_numbers=[],
        token_estimate=12,
    )

    store = QdrantVectorStore(collection_name="test_col", path=qdrant_dir)
    vecs = embedder.embed_documents([c1.text, c2.text])
    store.upsert_chunks([c1, c2], vecs)
    assert store.collection_stats()["points_count"] == 2
    retrieved = store.get_vectors_by_ids([c1.chunk_id])
    assert c1.chunk_id in retrieved and len(retrieved[c1.chunk_id]) == 64
    store.close()

    # Re-open from disk to prove durability
    reopened = QdrantVectorStore(collection_name="test_col", path=qdrant_dir)
    try:
        assert reopened.collection_stats()["points_count"] == 2
        pdf_hits = reopened.search(
            embedder.embed_query("vector retrieval Qdrant"),
            top_k=5,
            doc_type="pdf",
        )
        assert len(pdf_hits) == 1
        assert pdf_hits[0].doc_id == "doc-a"

        reopened.delete_by_doc_id("doc-a")
        assert reopened.collection_stats()["points_count"] == 1
    finally:
        reopened.close()
