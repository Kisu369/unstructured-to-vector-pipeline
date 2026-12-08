"""Integration tests for incremental content-hashing, chunk reuse, DLQ, and tombstones."""

from __future__ import annotations

from pathlib import Path

from tests.conftest import SpyEmbedder, create_sample_pdf
from u2v.pipeline import IngestionPipeline


def test_incremental_sync_skips_unchanged_and_reuses_unchanged_chunks(
    make_pipeline, spy_embedder: SpyEmbedder, tmp_path: Path
) -> None:
    pipeline: IngestionPipeline = make_pipeline(
        embedder=spy_embedder,
        chunk_min_tokens=15,
        chunk_max_tokens=80,
        chunk_overlap_sentences=0,
    )
    inbox = pipeline.settings.watch_dir
    inbox.mkdir(parents=True, exist_ok=True)

    # Create a multi-section HTML doc and a PDF
    html_file = inbox / "guide.html"
    html_file.write_text(
        """<html><body>
        <h1>Engineering Guide</h1>
        <h2>Section Alpha</h2>
        <p>Distributed ingestion pipelines compute SHA-256 hashes before parsing unstructured artifacts.
        Content-addressed caching prevents redundant vector generation across unchanged documents.</p>
        <h2>Section Beta</h2>
        <p>Original second section describing initial Kafka event retention and replay checkpoints.</p>
        </body></html>""",
        encoding="utf-8",
    )
    create_sample_pdf(
        inbox / "policy.pdf",
        "Security Policy",
        [("Access Control", "Contact admin@acme-corp.example for hardware MFA enrollment.")],
    )

    # Run 1: initial full ingestion
    run1 = pipeline.sync_repository()
    assert run1.files_scanned == 2
    assert run1.files_processed == 2
    assert run1.files_skipped_unchanged == 0
    assert run1.chunks_embedded >= 3
    assert run1.pii_entities_redacted >= 1
    calls_after_run1 = spy_embedder.total_texts_embedded
    assert calls_after_run1 == run1.chunks_embedded

    # Run 2: completely unchanged -> 0 files processed, 0 embeddings computed!
    run2 = pipeline.sync_repository()
    assert run2.files_scanned == 2
    assert run2.files_skipped_unchanged == 2
    assert run2.files_processed == 0
    assert run2.chunks_embedded == 0
    assert spy_embedder.total_texts_embedded == calls_after_run1

    # Modify ONLY Section Beta in guide.html -> policy.pdf skipped, Section Alpha chunk REUSED!
    html_file.write_text(
        """<html><body>
        <h1>Engineering Guide</h1>
        <h2>Section Alpha</h2>
        <p>Distributed ingestion pipelines compute SHA-256 hashes before parsing unstructured artifacts.
        Content-addressed caching prevents redundant vector generation across unchanged documents.</p>
        <h2>Section Beta</h2>
        <p>Updated second section describing Qdrant payload indexes and dead-letter queue recovery.</p>
        </body></html>""",
        encoding="utf-8",
    )
    run3 = pipeline.sync_repository()
    assert run3.files_skipped_unchanged == 1  # policy.pdf skipped completely
    assert run3.files_processed == 1  # guide.html updated
    assert run3.chunks_reused >= 1  # Section Alpha chunk reused without re-embedding!
    assert run3.chunks_embedded == 1  # Only Section Beta embedded!
    assert run3.chunks_deleted == 1  # Stale Section Beta vector removed!

    # Verify updated content is searchable and old Section Beta phrase is gone
    hits = pipeline.search("dead-letter queue recovery", top_k=3)
    assert any("dead-letter queue recovery" in h.text for h in hits)
    stale_hits = pipeline.search("Kafka event retention", top_k=5)
    assert all("initial Kafka event retention" not in h.text for h in stale_hits)


def test_file_deletion_removes_vectors_and_tombstones_catalog(
    make_pipeline, spy_embedder: SpyEmbedder
) -> None:
    pipeline: IngestionPipeline = make_pipeline(embedder=spy_embedder)
    inbox = pipeline.settings.watch_dir
    inbox.mkdir(parents=True, exist_ok=True)
    doc_path = inbox / "ephemeral.md"
    doc_path.write_text("# Ephemeral\n\nTemporary telemetry protocol details.", encoding="utf-8")

    run1 = pipeline.sync_repository()
    assert run1.files_processed == 1
    assert pipeline.vector_store.collection_stats()["points_count"] >= 1

    # Delete source file and sync
    doc_path.unlink()
    run2 = pipeline.sync_repository()
    assert run2.files_deleted == 1
    assert run2.chunks_deleted >= 1
    assert pipeline.vector_store.collection_stats()["points_count"] == 0
    assert pipeline.state_store.list_documents(include_deleted=False) == []


def test_dlq_isolates_corrupt_file_and_replays_when_fixed(
    make_pipeline, spy_embedder: SpyEmbedder
) -> None:
    pipeline: IngestionPipeline = make_pipeline(embedder=spy_embedder)
    inbox = pipeline.settings.watch_dir
    inbox.mkdir(parents=True, exist_ok=True)

    bad_pdf = inbox / "broken.pdf"
    bad_pdf.write_bytes(b"corrupt bytes")
    good_md = inbox / "healthy.md"
    good_md.write_text("# Healthy\n\nValid pipeline documentation.", encoding="utf-8")

    run1 = pipeline.sync_repository()
    assert run1.files_processed == 1
    assert run1.files_failed == 1
    assert run1.status == "completed_with_errors"
    dlq_items = pipeline.state_store.list_dlq()
    assert len(dlq_items) == 1
    assert dlq_items[0].relative_path == "broken.pdf"

    # Repair the PDF and replay DLQ
    create_sample_pdf(bad_pdf, "Repaired PDF", [("Recovered", "Now valid PDF text.")])
    replay_report = pipeline.replay_dlq()
    assert replay_report.files_processed == 1
    assert replay_report.files_failed == 0
    assert pipeline.state_store.list_dlq() == []
    assert len(pipeline.state_store.list_documents()) == 2
