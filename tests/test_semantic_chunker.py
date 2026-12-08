"""Tests for structure-aware semantic chunking."""

from __future__ import annotations

from u2v.chunking import SemanticChunker
from u2v.models import DocumentBlock, DocumentType, ParsedDocument


def test_semantic_chunker_preserves_section_boundaries_and_splits_topic_shifts() -> None:
    doc = ParsedDocument(
        doc_id="doc-sec",
        source_path="/tmp/spec.pdf",
        relative_path="spec.pdf",
        doc_type=DocumentType.PDF,
        doc_hash="hash123",
        file_size_bytes=500,
        title="Platform Spec",
        blocks=[
            DocumentBlock(
                text=(
                    "Kubernetes pods auto-scale based on CPU utilization and memory requests. "
                    "Cluster nodes run containerd and enforce network isolation policies across namespaces. "
                    "Pod disruption budgets ensure zero-downtime rolling upgrades during node maintenance. "
                    "Quarterly payroll taxes and dental insurance benefits renew in January for full-time staff. "
                    "Employees update direct deposit routing numbers and tax withholdings inside Workday. "
                    "Reimbursement claims require manager signoff within fourteen business days."
                ),
                section_path="Mixed Operations",
                page_number=1,
            ),
            DocumentBlock(
                text="Qdrant HNSW indexes store 384-dimensional cosine embeddings for enterprise search.",
                section_path="Vector Storage",
                page_number=2,
            ),
        ],
    )

    chunker = SemanticChunker(
        min_tokens=30,
        max_tokens=160,
        overlap_sentences=0,
        semantic_threshold=0.25,
    )
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 3
    # Sections never merge across distinct section_path headings
    assert chunks[-1].section_path == "Vector Storage"
    assert chunks[-1].page_numbers == [2]
    assert "[Document: Platform Spec | Section: Vector Storage]" in chunks[-1].text
    # Topic shift inside Mixed Operations separates Kubernetes from Payroll
    first_chunk_text = chunks[0].text
    assert "Kubernetes" in first_chunk_text
    assert "dental insurance" not in first_chunk_text


def test_semantic_chunker_respects_max_tokens_ceiling() -> None:
    long_sentences = " ".join(
        f"Sentence number {i} discusses incremental vector indexing pipelines and deterministic hashing."
        for i in range(40)
    )
    doc = ParsedDocument(
        doc_id="doc-long",
        source_path="/tmp/long.txt",
        relative_path="long.txt",
        doc_type=DocumentType.TEXT,
        doc_hash="hash-long",
        file_size_bytes=2000,
        title="Long Doc",
        blocks=[DocumentBlock(text=long_sentences, section_path="Body")],
    )
    chunker = SemanticChunker(min_tokens=20, max_tokens=90, overlap_sentences=1)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 5
    # Breadcrumb adds ~10 tokens; body stays bounded
    assert all(c.token_estimate <= 125 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
