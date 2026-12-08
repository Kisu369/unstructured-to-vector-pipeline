"""Shared pytest fixtures for the u2v test suite."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pymupdf
import pytest

from u2v.config import PipelineSettings
from u2v.embeddings.deterministic import DeterministicEmbedder
from u2v.pipeline import IngestionPipeline


class SpyEmbedder:
    """Wraps DeterministicEmbedder to record exact embedding invocations."""

    def __init__(self, dimensions: int = 128) -> None:
        self._inner = DeterministicEmbedder(dimensions=dimensions)
        self.calls: list[list[str]] = []

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    @property
    def model_name(self) -> str:
        return f"spy-{self._inner.model_name}"

    @property
    def total_texts_embedded(self) -> int:
        return sum(len(batch) for batch in self.calls)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        return self._inner.embed_documents(batch)

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)


def create_sample_pdf(path: Path, title: str, pages: list[tuple[str, str]]) -> Path:
    """Helper to write a real multi-page PDF with headings and body text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    doc.set_metadata({"title": title, "author": "Test Suite"})
    for heading, body in pages:
        page = doc.new_page(width=612, height=792)
        page.insert_text((50, 60), heading, fontsize=16, fontname="helv")
        page.insert_textbox(pymupdf.Rect(50, 95, 560, 740), body, fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def make_settings(tmp_path: Path):
    def _factory(**overrides) -> PipelineSettings:
        defaults = {
            "watch_dir": tmp_path / "inbox",
            "state_db": tmp_path / "state" / "manifest.db",
            "qdrant_path": tmp_path / "state" / "qdrant",
            "vector_backend": "qdrant",
            "embedder_provider": "deterministic",
            "embedding_dimensions": 128,
            "max_workers": 2,
            "chunk_min_tokens": 20,
            "chunk_max_tokens": 120,
            "chunk_overlap_sentences": 1,
        }
        defaults.update(overrides)
        return PipelineSettings(**defaults)

    return _factory


@pytest.fixture
def spy_embedder() -> SpyEmbedder:
    return SpyEmbedder(dimensions=128)


@pytest.fixture
def make_pipeline(make_settings):
    created: list[IngestionPipeline] = []

    def _factory(**kwargs) -> IngestionPipeline:
        embedder = kwargs.pop("embedder", None)
        settings = make_settings(**kwargs)
        p = IngestionPipeline(settings, embedder=embedder)
        created.append(p)
        return p

    yield _factory
    for p in created:
        p.close()
