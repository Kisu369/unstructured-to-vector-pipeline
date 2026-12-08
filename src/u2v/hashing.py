"""Deterministic content hashing and UUIDv5 helpers for idempotent ETL."""

from __future__ import annotations

import hashlib
import hmac
import uuid
from pathlib import Path

U2V_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://u2v.pipeline.local/ns")


def sha256_bytes(data: bytes) -> str:
    """Compute hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Compute hex SHA-256 digest of UTF-8 normalized text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream-hash a file without loading large PDFs/HTMLs into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def make_doc_id(relative_path: str) -> str:
    """Create a deterministic document identifier from its repository-relative path."""
    normalized = relative_path.replace("\\", "/").lstrip("./")
    return str(uuid.uuid5(U2V_NAMESPACE, f"doc:{normalized}"))


def make_chunk_id(doc_id: str, chunk_index: int, chunk_hash: str) -> str:
    """Create a deterministic UUIDv5 point ID compatible with Qdrant point IDs."""
    return str(uuid.uuid5(U2V_NAMESPACE, f"chunk:{doc_id}:{chunk_index}:{chunk_hash}"))


def hmac_pii_value(raw_value: str, salt: str) -> str:
    """One-way HMAC-SHA256 hash of a PII token for audit deduplication without storing secrets."""
    return hmac.new(
        salt.encode("utf-8"),
        raw_value.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:16]
