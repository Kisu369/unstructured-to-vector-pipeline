"""SQLite-backed ETL state catalog, lineage tracker, DLQ, and PII audit log."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from u2v.models import (
    DLQItem,
    DocumentRecord,
    DocumentStatus,
    PIIFinding,
    RunReport,
    SemanticChunk,
    utc_now_iso,
)


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    relative_path TEXT NOT NULL UNIQUE,
    doc_type TEXT NOT NULL,
    doc_hash TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'indexed',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    pii_redacted_count INTEGER NOT NULL DEFAULT 0,
    last_run_id TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(doc_hash);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chunk_hash TEXT NOT NULL,
    section_path TEXT NOT NULL,
    token_estimate INTEGER NOT NULL,
    pii_redacted_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(chunk_hash);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    trigger TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    files_scanned INTEGER NOT NULL DEFAULT 0,
    files_skipped_unchanged INTEGER NOT NULL DEFAULT 0,
    files_processed INTEGER NOT NULL DEFAULT 0,
    files_deleted INTEGER NOT NULL DEFAULT 0,
    files_failed INTEGER NOT NULL DEFAULT 0,
    chunks_total INTEGER NOT NULL DEFAULT 0,
    chunks_embedded INTEGER NOT NULL DEFAULT 0,
    chunks_reused INTEGER NOT NULL DEFAULT 0,
    chunks_deleted INTEGER NOT NULL DEFAULT 0,
    pii_entities_redacted INTEGER NOT NULL DEFAULT 0,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    notes_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS dlq (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL UNIQUE,
    source_path TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    doc_hash TEXT,
    error_stage TEXT NOT NULL,
    error_type TEXT NOT NULL,
    error_message TEXT NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pii_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    detector TEXT NOT NULL,
    occurrence_count INTEGER NOT NULL,
    masked_token TEXT NOT NULL,
    value_hmac TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pii_audit_doc ON pii_audit(doc_id);
"""


class StateStore:
    """Thread-safe SQLite metadata & incremental lineage store."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    # --- Documents & Chunks ---

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return DocumentRecord(**dict(row)) if row else None

    def list_documents(self, include_deleted: bool = False) -> list[DocumentRecord]:
        with self._connect() as conn:
            if include_deleted:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY updated_at DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE status != ? ORDER BY updated_at DESC",
                    (DocumentStatus.DELETED.value,),
                ).fetchall()
            return [DocumentRecord(**dict(r)) for r in rows]

    def get_active_documents_map(self) -> dict[str, DocumentRecord]:
        """Return active indexed/failed documents keyed by doc_id."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE status != ?",
                (DocumentStatus.DELETED.value,),
            ).fetchall()
            return {r["doc_id"]: DocumentRecord(**dict(r)) for r in rows}

    def get_document_chunks(self, doc_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index ASC",
                (doc_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_document_and_chunks(
        self,
        record: DocumentRecord,
        chunks: list[SemanticChunk],
    ) -> None:
        """Atomically persist document metadata and its current chunk lineage."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, source_path, relative_path, doc_type, doc_hash,
                    config_hash, file_size_bytes, mtime_ns, title, status,
                    chunk_count, pii_redacted_count, last_run_id, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source_path = excluded.source_path,
                    relative_path = excluded.relative_path,
                    doc_type = excluded.doc_type,
                    doc_hash = excluded.doc_hash,
                    config_hash = excluded.config_hash,
                    file_size_bytes = excluded.file_size_bytes,
                    mtime_ns = excluded.mtime_ns,
                    title = excluded.title,
                    status = excluded.status,
                    chunk_count = excluded.chunk_count,
                    pii_redacted_count = excluded.pii_redacted_count,
                    last_run_id = excluded.last_run_id,
                    updated_at = excluded.updated_at
                """,
                (
                    record.doc_id,
                    record.source_path,
                    record.relative_path,
                    record.doc_type,
                    record.doc_hash,
                    record.config_hash,
                    record.file_size_bytes,
                    record.mtime_ns,
                    record.title,
                    record.status,
                    record.chunk_count,
                    record.pii_redacted_count,
                    record.last_run_id,
                    now,
                ),
            )
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (record.doc_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, chunk_index, chunk_hash,
                    section_path, token_estimate, pii_redacted_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.chunk_index,
                        c.chunk_hash,
                        c.section_path,
                        c.token_estimate,
                        c.pii_redacted_count,
                        now,
                    )
                    for c in chunks
                ],
            )
            conn.execute(
                "DELETE FROM dlq WHERE doc_id = ?",
                (record.doc_id,),
            )

    def mark_document_deleted(self, doc_id: str, run_id: str | None = None) -> int:
        """Mark a deleted source file as tombstoned and remove its tracked chunks."""
        now = utc_now_iso()
        with self._connect() as conn:
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM chunks WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            chunk_count = int(count_row["cnt"]) if count_row else 0
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute(
                """
                UPDATE documents
                SET status = ?, chunk_count = 0, last_run_id = ?, updated_at = ?
                WHERE doc_id = ?
                """,
                (DocumentStatus.DELETED.value, run_id, now, doc_id),
            )
            conn.execute("DELETE FROM dlq WHERE doc_id = ?", (doc_id,))
            return chunk_count

    # --- PII Audit Trail ---

    def record_pii_findings(
        self, doc_id: str, run_id: str, findings: list[PIIFinding]
    ) -> None:
        if not findings:
            return
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM pii_audit WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO pii_audit (
                    doc_id, run_id, entity_type, detector,
                    occurrence_count, masked_token, value_hmac, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        doc_id,
                        run_id,
                        f.entity_type,
                        f.detector,
                        f.count,
                        f.masked_token,
                        f.value_hmac,
                        now,
                    )
                    for f in findings
                ],
            )

    def get_pii_audit_for_doc(self, doc_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM pii_audit WHERE doc_id = ? ORDER BY id ASC",
                (doc_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_pii_summary(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT entity_type, COALESCE(SUM(occurrence_count), 0) AS total
                FROM pii_audit
                GROUP BY entity_type
                ORDER BY total DESC
                """
            ).fetchall()
            return {r["entity_type"]: int(r["total"]) for r in rows}

    # --- Dead Letter Queue ---

    def record_dlq(self, item: DLQItem) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dlq (
                    doc_id, source_path, relative_path, doc_hash,
                    error_stage, error_type, error_message, retry_count,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source_path = excluded.source_path,
                    relative_path = excluded.relative_path,
                    doc_hash = excluded.doc_hash,
                    error_stage = excluded.error_stage,
                    error_type = excluded.error_type,
                    error_message = excluded.error_message,
                    retry_count = dlq.retry_count + 1,
                    status = 'pending',
                    updated_at = excluded.updated_at
                """,
                (
                    item.doc_id,
                    item.source_path,
                    item.relative_path,
                    item.doc_hash,
                    item.error_stage,
                    item.error_type,
                    item.error_message[:2000],
                    item.retry_count,
                    item.status,
                    now,
                    now,
                ),
            )

    def list_dlq(self, status: str | None = None) -> list[DLQItem]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM dlq WHERE status = ? ORDER BY updated_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM dlq ORDER BY updated_at DESC"
                ).fetchall()
            return [DLQItem(**dict(r)) for r in rows]

    def remove_dlq(self, doc_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM dlq WHERE doc_id = ?", (doc_id,))

    # --- Pipeline Runs & Stats ---

    def save_run(self, report: RunReport) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, trigger, started_at, finished_at, status,
                    files_scanned, files_skipped_unchanged, files_processed,
                    files_deleted, files_failed, chunks_total, chunks_embedded,
                    chunks_reused, chunks_deleted, pii_entities_redacted,
                    duration_ms, notes_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    finished_at = excluded.finished_at,
                    status = excluded.status,
                    files_scanned = excluded.files_scanned,
                    files_skipped_unchanged = excluded.files_skipped_unchanged,
                    files_processed = excluded.files_processed,
                    files_deleted = excluded.files_deleted,
                    files_failed = excluded.files_failed,
                    chunks_total = excluded.chunks_total,
                    chunks_embedded = excluded.chunks_embedded,
                    chunks_reused = excluded.chunks_reused,
                    chunks_deleted = excluded.chunks_deleted,
                    pii_entities_redacted = excluded.pii_entities_redacted,
                    duration_ms = excluded.duration_ms,
                    notes_json = excluded.notes_json
                """,
                (
                    report.run_id,
                    report.trigger,
                    report.started_at,
                    report.finished_at,
                    report.status,
                    report.files_scanned,
                    report.files_skipped_unchanged,
                    report.files_processed,
                    report.files_deleted,
                    report.files_failed,
                    report.chunks_total,
                    report.chunks_embedded,
                    report.chunks_reused,
                    report.chunks_deleted,
                    report.pii_entities_redacted,
                    report.duration_ms,
                    json.dumps(report.notes),
                ),
            )

    def list_runs(self, limit: int = 25) -> list[RunReport]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
            results: list[RunReport] = []
            for r in rows:
                data = dict(r)
                notes_raw = data.pop("notes_json", "[]")
                data["notes"] = json.loads(notes_raw) if notes_raw else []
                results.append(RunReport(**data))
            return results

    def get_aggregate_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            doc_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS indexed_documents,
                    COALESCE(SUM(chunk_count), 0) AS active_chunks,
                    COALESCE(SUM(pii_redacted_count), 0) AS total_pii_redacted,
                    COALESCE(SUM(file_size_bytes), 0) AS total_bytes
                FROM documents
                WHERE status = ?
                """,
                (DocumentStatus.INDEXED.value,),
            ).fetchone()
            dlq_row = conn.execute(
                "SELECT COUNT(*) AS pending_dlq FROM dlq WHERE status = 'pending'"
            ).fetchone()
            run_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    COALESCE(SUM(files_skipped_unchanged), 0) AS total_files_skipped,
                    COALESCE(SUM(chunks_embedded), 0) AS total_chunks_embedded,
                    COALESCE(SUM(chunks_reused), 0) AS total_chunks_reused
                FROM runs
                """
            ).fetchone()
            return {
                "indexed_documents": int(doc_row["indexed_documents"]),
                "active_chunks": int(doc_row["active_chunks"]),
                "total_pii_redacted": int(doc_row["total_pii_redacted"]),
                "total_bytes": int(doc_row["total_bytes"]),
                "pending_dlq": int(dlq_row["pending_dlq"]),
                "total_runs": int(run_row["total_runs"]),
                "total_files_skipped": int(run_row["total_files_skipped"]),
                "total_chunks_embedded": int(run_row["total_chunks_embedded"]),
                "total_chunks_reused": int(run_row["total_chunks_reused"]),
                "pii_by_entity": self.get_pii_summary(),
            }
