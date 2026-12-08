"""Pipeline configuration with deterministic ETL config fingerprinting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class PipelineSettings(BaseSettings):
    """Runtime settings for the unstructured-to-vector ingestion pipeline."""

    model_config = SettingsConfigDict(
        env_prefix="U2V_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Repository & state storage
    watch_dir: Path = Field(default=Path("./data/inbox"))
    state_db: Path = Field(default=Path("./.u2v_state/manifest.db"))

    # Vector DB configuration
    vector_backend: Literal["qdrant", "memory", "chromadb"] = Field(default="qdrant")
    qdrant_path: Path | None = Field(default=Path("./.u2v_state/qdrant"))
    qdrant_url: str | None = Field(default=None)
    qdrant_api_key: str | None = Field(default=None)
    chroma_path: Path = Field(default=Path("./.u2v_state/chroma"))
    collection_name: str = Field(default="enterprise_docs")

    # Embedding configuration
    embedder_provider: Literal[
        "fastembed", "sentence-transformers", "openai", "gemini", "deterministic"
    ] = Field(default="fastembed")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_batch_size: int = Field(default=32, ge=1, le=512)
    embedding_dimensions: int = Field(default=384, ge=16, le=4096)
    openai_api_key: str | None = Field(default=None)
    gemini_api_key: str | None = Field(default=None)

    # Parallel parsing
    max_workers: int = Field(default=4, ge=1, le=32)
    parallel_mode: Literal["thread", "process"] = Field(default="thread")
    supported_extensions: tuple[str, ...] = (".pdf", ".html", ".htm", ".md", ".txt")
    max_retries: int = Field(default=3, ge=1, le=10)

    # Semantic chunking
    chunk_min_tokens: int = Field(default=60, ge=10)
    chunk_max_tokens: int = Field(default=380, ge=40)
    chunk_overlap_sentences: int = Field(default=1, ge=0, le=5)
    semantic_threshold: float = Field(default=0.22, ge=0.0, le=1.0)
    prefix_section_breadcrumbs: bool = Field(default=True)

    # PII Redaction
    pii_mode: Literal["hybrid", "deterministic", "presidio", "off"] = Field(default="hybrid")
    pii_audit_salt: str = Field(default="u2v-default-salt-change-in-prod")
    pii_pseudonymize: bool = Field(default=False)

    # Watcher
    watch_debounce_seconds: float = Field(default=0.8, ge=0.1, le=30.0)
    reconcile_interval_seconds: float = Field(default=30.0, ge=2.0, le=3600.0)

    # API
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)

    def ensure_directories(self) -> None:
        """Create required local directories if they do not exist."""
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self.state_db.parent.mkdir(parents=True, exist_ok=True)
        if self.vector_backend == "qdrant" and self.qdrant_url is None and self.qdrant_path:
            self.qdrant_path.mkdir(parents=True, exist_ok=True)
        if self.vector_backend == "chromadb":
            self.chroma_path.mkdir(parents=True, exist_ok=True)

    def config_fingerprint(self) -> str:
        """Compute deterministic SHA-256 fingerprint of transform/embedding settings.

        If chunking, PII mode, or embedding model changes, existing documents
        automatically detect a stale config fingerprint and re-index cleanly.
        """
        payload = {
            "embedder_provider": self.embedder_provider,
            "embedding_model": self.embedding_model,
            "chunk_min_tokens": self.chunk_min_tokens,
            "chunk_max_tokens": self.chunk_max_tokens,
            "chunk_overlap_sentences": self.chunk_overlap_sentences,
            "semantic_threshold": self.semantic_threshold,
            "prefix_section_breadcrumbs": self.prefix_section_breadcrumbs,
            "pii_mode": self.pii_mode,
            "pii_pseudonymize": self.pii_pseudonymize,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
