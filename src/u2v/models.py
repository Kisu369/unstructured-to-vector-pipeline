"""Typed domain models across parsing, PII redaction, chunking, ETL state, and search."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class DocumentType(str, Enum):
    PDF = "pdf"
    HTML = "html"
    MARKDOWN = "markdown"
    TEXT = "text"


class DocumentStatus(str, Enum):
    INDEXED = "indexed"
    FAILED = "failed"
    DELETED = "deleted"


class DocumentBlock(BaseModel):
    """A coherent structural block extracted from a raw document."""

    text: str
    section_path: str = "Root"
    heading_level: int = 0
    page_number: int | None = None
    block_type: str = "paragraph"


class ParsedDocument(BaseModel):
    """Normalized intermediate representation produced by document parsers."""

    doc_id: str
    source_path: str
    relative_path: str
    doc_type: DocumentType
    doc_hash: str
    file_size_bytes: int
    title: str = ""
    page_count: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    blocks: list[DocumentBlock] = Field(default_factory=list)
    parse_duration_ms: float = 0.0


class PIIFinding(BaseModel):
    """Audit record for a single redacted PII entity (never stores raw secret)."""

    entity_type: str
    detector: str
    count: int = 1
    masked_token: str
    value_hmac: str
    confidence: float = 1.0


class RedactionResult(BaseModel):
    """Output of PII redaction over text or document blocks."""

    redacted_text: str
    findings: list[PIIFinding] = Field(default_factory=list)
    total_redactions: int = 0
    engines_used: list[str] = Field(default_factory=list)


class SemanticChunk(BaseModel):
    """Chunk ready for embedding and vector DB upsert."""

    chunk_id: str
    doc_id: str
    source_path: str
    relative_path: str
    doc_type: DocumentType
    doc_hash: str
    chunk_hash: str
    chunk_index: int
    text: str
    section_path: str = "Root"
    page_numbers: list[int] = Field(default_factory=list)
    token_estimate: int = 0
    pii_redacted_count: int = 0
    pii_entities: list[str] = Field(default_factory=list)
    title: str = ""
    ingested_at: str = Field(default_factory=utc_now_iso)


class DocumentRecord(BaseModel):
    """Persisted metadata row for an ingested source document."""

    doc_id: str
    source_path: str
    relative_path: str
    doc_type: str
    doc_hash: str
    config_hash: str
    file_size_bytes: int
    mtime_ns: int
    title: str = ""
    status: str = DocumentStatus.INDEXED.value
    chunk_count: int = 0
    pii_redacted_count: int = 0
    last_run_id: str | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


class DLQItem(BaseModel):
    """Dead-letter queue record for a failed file ingestion attempt."""

    id: int | None = None
    doc_id: str
    source_path: str
    relative_path: str
    doc_hash: str | None = None
    error_stage: str
    error_type: str
    error_message: str
    retry_count: int = 1
    status: str = "pending"
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class RunReport(BaseModel):
    """Telemetry summary for a single pipeline execution."""

    run_id: str
    trigger: str = "manual"
    started_at: str = Field(default_factory=utc_now_iso)
    finished_at: str | None = None
    status: str = "running"
    files_scanned: int = 0
    files_skipped_unchanged: int = 0
    files_processed: int = 0
    files_deleted: int = 0
    files_failed: int = 0
    chunks_total: int = 0
    chunks_embedded: int = 0
    chunks_reused: int = 0
    chunks_deleted: int = 0
    pii_entities_redacted: int = 0
    duration_ms: float = 0.0
    notes: list[str] = Field(default_factory=list)


class SearchResult(BaseModel):
    """Vector search hit returned by the retrieval layer."""

    chunk_id: str
    score: float
    text: str
    doc_id: str
    relative_path: str
    doc_type: str
    title: str = ""
    section_path: str = "Root"
    page_numbers: list[int] = Field(default_factory=list)
    pii_redacted_count: int = 0
    chunk_hash: str = ""
