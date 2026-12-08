"""End-to-end incremental Unstructured-to-Vector ETL orchestrator."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from u2v.chunking import SemanticChunker
from u2v.config import PipelineSettings
from u2v.embeddings import Embedder, build_embedder
from u2v.hashing import make_doc_id, sha256_file
from u2v.models import (
    DLQItem,
    DocumentRecord,
    DocumentStatus,
    RunReport,
    SearchResult,
    SemanticChunk,
    utc_now_iso,
)
from u2v.parsers.pool import ParseTask, parse_files_parallel
from u2v.pii import PIIRedactor
from u2v.state_store import StateStore
from u2v.vectorstore import VectorStore, build_vector_store

logger = logging.getLogger("u2v.pipeline")


@dataclass(slots=True)
class _CandidateFile:
    path: Path
    doc_id: str
    relative_path: str
    doc_hash: str
    file_size_bytes: int
    mtime_ns: int


class IngestionPipeline:
    """Coordinates scanning, hashing, parallel parsing, PII redaction, chunking, embedding, and upserts."""

    def __init__(
        self,
        settings: PipelineSettings | None = None,
        *,
        state_store: StateStore | None = None,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        redactor: PIIRedactor | None = None,
        chunker: SemanticChunker | None = None,
    ) -> None:
        self.settings = settings or PipelineSettings()
        self.settings.ensure_directories()

        self.state_store = state_store or StateStore(self.settings.state_db)
        self.embedder = embedder or build_embedder(self.settings)
        self.vector_store = vector_store or build_vector_store(self.settings)
        self.redactor = redactor or PIIRedactor(
            mode=self.settings.pii_mode,
            audit_salt=self.settings.pii_audit_salt,
            pseudonymize=self.settings.pii_pseudonymize,
        )
        self.chunker = chunker or SemanticChunker(
            min_tokens=self.settings.chunk_min_tokens,
            max_tokens=self.settings.chunk_max_tokens,
            overlap_sentences=self.settings.chunk_overlap_sentences,
            semantic_threshold=self.settings.semantic_threshold,
            prefix_section_breadcrumbs=self.settings.prefix_section_breadcrumbs,
        )
        self._sync_lock = threading.RLock()

    def close(self) -> None:
        self.vector_store.close()

    def _is_supported(self, path: Path) -> bool:
        if not path.is_file():
            return False
        if any(part.startswith(".") for part in path.parts):
            return False
        return path.suffix.lower() in {ext.lower() for ext in self.settings.supported_extensions}

    def scan_repository(self, repo_dir: Path | None = None) -> list[Path]:
        root = Path(repo_dir or self.settings.watch_dir).resolve()
        if not root.exists():
            return []
        files: list[Path] = []
        for path in sorted(root.rglob("*")):
            try:
                rel_parts = path.relative_to(root).parts
            except ValueError:
                continue
            if any(part.startswith(".") for part in rel_parts):
                continue
            if path.is_file() and path.suffix.lower() in {
                ext.lower() for ext in self.settings.supported_extensions
            }:
                files.append(path)
        return files

    def _build_candidate(self, path: Path, root: Path) -> _CandidateFile:
        rel_path = path.resolve().relative_to(root.resolve()).as_posix()
        stat = path.stat()
        return _CandidateFile(
            path=path.resolve(),
            doc_id=make_doc_id(rel_path),
            relative_path=rel_path,
            doc_hash=sha256_file(path),
            file_size_bytes=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
        )

    def _apply_chunk_diff_and_upsert(
        self,
        *,
        candidate: _CandidateFile,
        new_chunks: list[SemanticChunk],
        existing_record: DocumentRecord | None,
        config_hash: str,
        force: bool,
    ) -> tuple[int, int, int]:
        """Compute chunk-level delta, embed only changed chunks, and upsert into VectorStore.

        Returns (chunks_embedded, chunks_reused, chunks_deleted).
        """
        can_reuse = (
            not force
            and existing_record is not None
            and existing_record.status == DocumentStatus.INDEXED.value
            and existing_record.config_hash == config_hash
        )

        old_rows = (
            self.state_store.get_document_chunks(candidate.doc_id)
            if existing_record is not None
            else []
        )
        old_ids = {row["chunk_id"] for row in old_rows}
        old_id_to_hash = {row["chunk_id"]: row["chunk_hash"] for row in old_rows}
        old_hash_to_id: dict[str, str] = {}
        for row in old_rows:
            old_hash_to_id.setdefault(row["chunk_hash"], row["chunk_id"])

        new_ids = {c.chunk_id for c in new_chunks}
        stale_ids = sorted(old_ids - new_ids)

        exact_reuse_count = 0
        shifted_reuse_chunks: list[tuple[SemanticChunk, str]] = []
        chunks_to_embed: list[SemanticChunk] = []

        for chunk in new_chunks:
            if (
                can_reuse
                and chunk.chunk_id in old_id_to_hash
                and old_id_to_hash[chunk.chunk_id] == chunk.chunk_hash
            ):
                exact_reuse_count += 1
            elif can_reuse and chunk.chunk_hash in old_hash_to_id:
                shifted_reuse_chunks.append((chunk, old_hash_to_id[chunk.chunk_hash]))
            else:
                chunks_to_embed.append(chunk)

        chunks_reused = exact_reuse_count
        chunks_to_upsert: list[SemanticChunk] = []
        vectors_to_upsert: list[list[float]] = []

        if shifted_reuse_chunks:
            lookup_ids = sorted({old_cid for _, old_cid in shifted_reuse_chunks})
            cached_vectors = self.vector_store.get_vectors_by_ids(lookup_ids)
            for chunk, old_cid in shifted_reuse_chunks:
                vec = cached_vectors.get(old_cid)
                if vec is not None:
                    chunks_reused += 1
                    chunks_to_upsert.append(chunk)
                    vectors_to_upsert.append(vec)
                else:
                    chunks_to_embed.append(chunk)

        if chunks_to_embed:
            embedded_vecs = self.embedder.embed_documents(
                [c.text for c in chunks_to_embed]
            )
            chunks_to_upsert.extend(chunks_to_embed)
            vectors_to_upsert.extend(embedded_vecs)

        if chunks_to_upsert:
            self.vector_store.upsert_chunks(chunks_to_upsert, vectors_to_upsert)
        else:
            # Ensure collection exists even when all chunks were reused
            self.vector_store.ensure_collection(self.embedder.dimensions)

        if stale_ids:
            self.vector_store.delete_by_chunk_ids(stale_ids)

        return len(chunks_to_embed), chunks_reused, len(stale_ids)

    def sync_repository(
        self,
        repo_dir: Path | None = None,
        *,
        force: bool = False,
        dry_run: bool = False,
        trigger: str = "manual",
        max_workers: int | None = None,
    ) -> RunReport:
        """Run an incremental ETL sync across `repo_dir` with parallel parsing and tombstone cleanup."""
        with self._sync_lock:
            started = time.perf_counter()
            root = Path(repo_dir or self.settings.watch_dir).resolve()
            root.mkdir(parents=True, exist_ok=True)
            run_id = f"run-{uuid.uuid4().hex[:12]}"
            report = RunReport(run_id=run_id, trigger=trigger, status="running")
            if not dry_run:
                self.state_store.save_run(report)

            config_hash = self.settings.config_fingerprint()
            discovered_paths = self.scan_repository(root)
            report.files_scanned = len(discovered_paths)

            active_docs = self.state_store.get_active_documents_map()
            discovered_doc_ids: set[str] = set()
            candidates: list[_CandidateFile] = []

            for path in discovered_paths:
                cand = self._build_candidate(path, root)
                discovered_doc_ids.add(cand.doc_id)
                existing = active_docs.get(cand.doc_id)

                if (
                    not force
                    and existing is not None
                    and existing.status == DocumentStatus.INDEXED.value
                    and existing.doc_hash == cand.doc_hash
                    and existing.config_hash == config_hash
                ):
                    report.files_skipped_unchanged += 1
                    continue

                candidates.append(cand)

            # Reconcile deleted source files
            deleted_doc_ids = set(active_docs.keys()) - discovered_doc_ids
            for del_doc_id in sorted(deleted_doc_ids):
                if not dry_run:
                    self.vector_store.delete_by_doc_id(del_doc_id)
                    removed_chunks = self.state_store.mark_document_deleted(
                        del_doc_id, run_id=run_id
                    )
                    report.chunks_deleted += removed_chunks
                report.files_deleted += 1

            if dry_run:
                report.files_processed = len(candidates)
                report.status = "dry_run"
                report.finished_at = utc_now_iso()
                report.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                report.notes.append(
                    f"Dry run: {len(candidates)} file(s) would be processed, "
                    f"{report.files_skipped_unchanged} skipped, {report.files_deleted} deleted."
                )
                return report

            parse_tasks = [
                ParseTask(
                    path=c.path,
                    doc_id=c.doc_id,
                    relative_path=c.relative_path,
                    doc_hash=c.doc_hash,
                )
                for c in candidates
            ]
            cand_by_doc_id = {c.doc_id: c for c in candidates}

            outcomes = parse_files_parallel(
                parse_tasks,
                max_workers=max_workers or self.settings.max_workers,
                mode=self.settings.parallel_mode,
            )

            for outcome in outcomes:
                cand = cand_by_doc_id[outcome.task.doc_id]
                if not outcome.ok or outcome.document is None:
                    report.files_failed += 1
                    self.state_store.record_dlq(
                        DLQItem(
                            doc_id=cand.doc_id,
                            source_path=str(cand.path),
                            relative_path=cand.relative_path,
                            doc_hash=cand.doc_hash,
                            error_stage="parse",
                            error_type=outcome.error_type or "ParseError",
                            error_message=outcome.error_message or "Unknown parse error",
                        )
                    )
                    continue

                try:
                    clean_doc, findings, doc_pii_count = self.redactor.redact_document(
                        outcome.document
                    )
                    entity_types = sorted({f.entity_type for f in findings})
                    new_chunks = self.chunker.chunk_document(
                        clean_doc,
                        redacted_entity_types=entity_types,
                        total_doc_redactions=doc_pii_count,
                    )
                    if not new_chunks:
                        raise ValueError("Semantic chunker produced zero chunks.")

                    existing = active_docs.get(cand.doc_id)
                    embedded, reused, deleted = self._apply_chunk_diff_and_upsert(
                        candidate=cand,
                        new_chunks=new_chunks,
                        existing_record=existing,
                        config_hash=config_hash,
                        force=force,
                    )

                    record = DocumentRecord(
                        doc_id=cand.doc_id,
                        source_path=str(cand.path),
                        relative_path=cand.relative_path,
                        doc_type=clean_doc.doc_type.value,
                        doc_hash=cand.doc_hash,
                        config_hash=config_hash,
                        file_size_bytes=cand.file_size_bytes,
                        mtime_ns=cand.mtime_ns,
                        title=clean_doc.title,
                        status=DocumentStatus.INDEXED.value,
                        chunk_count=len(new_chunks),
                        pii_redacted_count=doc_pii_count,
                        last_run_id=run_id,
                    )
                    self.state_store.upsert_document_and_chunks(record, new_chunks)
                    if findings:
                        self.state_store.record_pii_findings(
                            cand.doc_id, run_id, findings
                        )

                    report.files_processed += 1
                    report.chunks_total += len(new_chunks)
                    report.chunks_embedded += embedded
                    report.chunks_reused += reused
                    report.chunks_deleted += deleted
                    report.pii_entities_redacted += doc_pii_count
                except Exception as exc:
                    logger.exception("Pipeline transform/load failed for %s", cand.relative_path)
                    report.files_failed += 1
                    self.state_store.record_dlq(
                        DLQItem(
                            doc_id=cand.doc_id,
                            source_path=str(cand.path),
                            relative_path=cand.relative_path,
                            doc_hash=cand.doc_hash,
                            error_stage="transform_load",
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                        )
                    )

            report.status = "completed_with_errors" if report.files_failed else "completed"
            report.finished_at = utc_now_iso()
            report.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            self.state_store.save_run(report)
            return report

    def ingest_single_file(
        self,
        file_path: Path,
        *,
        repo_dir: Path | None = None,
        force: bool = False,
        trigger: str = "watcher",
    ) -> RunReport:
        """Incrementally ingest or update a single file (e.g., from watchdog or upload)."""
        with self._sync_lock:
            started = time.perf_counter()
            root = Path(repo_dir or self.settings.watch_dir).resolve()
            resolved = Path(file_path).resolve()
            run_id = f"run-{uuid.uuid4().hex[:12]}"
            report = RunReport(
                run_id=run_id,
                trigger=trigger,
                status="running",
                files_scanned=1,
            )

            if not resolved.exists() or not self._is_supported(resolved):
                report.status = "skipped"
                report.finished_at = utc_now_iso()
                report.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                return report

            cand = self._build_candidate(resolved, root)
            config_hash = self.settings.config_fingerprint()
            existing = self.state_store.get_document(cand.doc_id)

            if (
                not force
                and existing is not None
                and existing.status == DocumentStatus.INDEXED.value
                and existing.doc_hash == cand.doc_hash
                and existing.config_hash == config_hash
            ):
                report.files_skipped_unchanged = 1
                report.status = "completed"
                report.finished_at = utc_now_iso()
                report.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                self.state_store.save_run(report)
                return report

            outcomes = parse_files_parallel(
                [
                    ParseTask(
                        path=cand.path,
                        doc_id=cand.doc_id,
                        relative_path=cand.relative_path,
                        doc_hash=cand.doc_hash,
                    )
                ],
                max_workers=1,
                mode="thread",
            )
            outcome = outcomes[0]
            if not outcome.ok or outcome.document is None:
                report.files_failed = 1
                self.state_store.record_dlq(
                    DLQItem(
                        doc_id=cand.doc_id,
                        source_path=str(cand.path),
                        relative_path=cand.relative_path,
                        doc_hash=cand.doc_hash,
                        error_stage="parse",
                        error_type=outcome.error_type or "ParseError",
                        error_message=outcome.error_message or "Unknown parse error",
                    )
                )
                report.status = "completed_with_errors"
                report.finished_at = utc_now_iso()
                report.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                self.state_store.save_run(report)
                return report

            try:
                clean_doc, findings, doc_pii_count = self.redactor.redact_document(
                    outcome.document
                )
                entity_types = sorted({f.entity_type for f in findings})
                new_chunks = self.chunker.chunk_document(
                    clean_doc,
                    redacted_entity_types=entity_types,
                    total_doc_redactions=doc_pii_count,
                )
                embedded, reused, deleted = self._apply_chunk_diff_and_upsert(
                    candidate=cand,
                    new_chunks=new_chunks,
                    existing_record=existing,
                    config_hash=config_hash,
                    force=force,
                )
                record = DocumentRecord(
                    doc_id=cand.doc_id,
                    source_path=str(cand.path),
                    relative_path=cand.relative_path,
                    doc_type=clean_doc.doc_type.value,
                    doc_hash=cand.doc_hash,
                    config_hash=config_hash,
                    file_size_bytes=cand.file_size_bytes,
                    mtime_ns=cand.mtime_ns,
                    title=clean_doc.title,
                    status=DocumentStatus.INDEXED.value,
                    chunk_count=len(new_chunks),
                    pii_redacted_count=doc_pii_count,
                    last_run_id=run_id,
                )
                self.state_store.upsert_document_and_chunks(record, new_chunks)
                if findings:
                    self.state_store.record_pii_findings(cand.doc_id, run_id, findings)
                report.files_processed = 1
                report.chunks_total = len(new_chunks)
                report.chunks_embedded = embedded
                report.chunks_reused = reused
                report.chunks_deleted = deleted
                report.pii_entities_redacted = doc_pii_count
                report.status = "completed"
            except Exception as exc:
                report.files_failed = 1
                self.state_store.record_dlq(
                    DLQItem(
                        doc_id=cand.doc_id,
                        source_path=str(cand.path),
                        relative_path=cand.relative_path,
                        doc_hash=cand.doc_hash,
                        error_stage="transform_load",
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                    )
                )
                report.status = "completed_with_errors"

            report.finished_at = utc_now_iso()
            report.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            self.state_store.save_run(report)
            return report

    def handle_deleted_file(
        self, file_path: Path, *, repo_dir: Path | None = None
    ) -> RunReport:
        """Delete orphaned vectors and tombstone document metadata when a file is removed."""
        with self._sync_lock:
            started = time.perf_counter()
            root = Path(repo_dir or self.settings.watch_dir).resolve()
            resolved = Path(file_path).resolve()
            rel_path = resolved.relative_to(root).as_posix()
            doc_id = make_doc_id(rel_path)
            run_id = f"run-{uuid.uuid4().hex[:12]}"

            self.vector_store.delete_by_doc_id(doc_id)
            deleted_chunks = self.state_store.mark_document_deleted(doc_id, run_id=run_id)
            report = RunReport(
                run_id=run_id,
                trigger="watcher_delete",
                status="completed",
                files_deleted=1,
                chunks_deleted=deleted_chunks,
                finished_at=utc_now_iso(),
                duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
            self.state_store.save_run(report)
            return report

    def replay_dlq(self) -> RunReport:
        """Retry all pending items in the dead-letter queue."""
        with self._sync_lock:
            started = time.perf_counter()
            items = self.state_store.list_dlq(status="pending")
            run_id = f"run-{uuid.uuid4().hex[:12]}"
            combined = RunReport(
                run_id=run_id,
                trigger="dlq_replay",
                files_scanned=len(items),
            )
            for item in items:
                path = Path(item.source_path)
                if not path.exists():
                    self.state_store.remove_dlq(item.doc_id)
                    combined.files_deleted += 1
                    continue
                sub = self.ingest_single_file(path, force=True, trigger="dlq_replay")
                combined.files_processed += sub.files_processed
                combined.files_failed += sub.files_failed
                combined.chunks_total += sub.chunks_total
                combined.chunks_embedded += sub.chunks_embedded
                combined.pii_entities_redacted += sub.pii_entities_redacted
            combined.status = (
                "completed_with_errors" if combined.files_failed else "completed"
            )
            combined.finished_at = utc_now_iso()
            combined.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
            self.state_store.save_run(combined)
            return combined

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_type: str | None = None,
        doc_id: str | None = None,
        relative_path_prefix: str | None = None,
    ) -> list[SearchResult]:
        if not query.strip():
            return []
        query_vec = self.embedder.embed_query(query)
        return self.vector_store.search(
            query_vec,
            top_k=top_k,
            doc_type=doc_type,
            doc_id=doc_id,
            relative_path_prefix=relative_path_prefix,
        )

    def status_snapshot(self) -> dict[str, Any]:
        stats = self.state_store.get_aggregate_stats()
        stats["vector_store"] = self.vector_store.collection_stats()
        stats["embedder"] = {
            "provider": self.settings.embedder_provider,
            "model": self.embedder.model_name,
        }
        stats["pii"] = {
            "mode": self.settings.pii_mode,
            "presidio_active": self.redactor.presidio_active,
        }
        stats["config_fingerprint"] = self.settings.config_fingerprint()
        stats["watch_dir"] = str(self.settings.watch_dir.resolve())
        return stats
