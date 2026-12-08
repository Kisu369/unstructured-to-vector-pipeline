"""Parallel document parsing pool with per-file error isolation."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from u2v.models import ParsedDocument
from u2v.parsers.base import parse_document_file


@dataclass(slots=True)
class ParseTask:
    path: Path
    doc_id: str
    relative_path: str
    doc_hash: str


@dataclass(slots=True)
class ParseOutcome:
    task: ParseTask
    document: ParsedDocument | None = None
    error_type: str | None = None
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.document is not None and self.error_message is None


def _parse_single_worker(
    path_str: str, doc_id: str, relative_path: str, doc_hash: str
) -> ParsedDocument:
    """Top-level picklable worker function for ProcessPoolExecutor or ThreadPoolExecutor."""
    return parse_document_file(
        Path(path_str),
        doc_id=doc_id,
        relative_path=relative_path,
        doc_hash=doc_hash,
    )


def parse_files_parallel(
    tasks: list[ParseTask],
    *,
    max_workers: int = 4,
    mode: Literal["thread", "process"] = "thread",
) -> list[ParseOutcome]:
    """Parse multiple PDF/HTML/text files concurrently without failing the whole batch."""
    if not tasks:
        return []

    workers = max(1, min(max_workers, len(tasks)))
    executor_cls = ProcessPoolExecutor if mode == "process" and workers > 1 else ThreadPoolExecutor
    outcomes: list[ParseOutcome] = []

    with executor_cls(max_workers=workers) as executor:
        future_map = {
            executor.submit(
                _parse_single_worker,
                str(t.path),
                t.doc_id,
                t.relative_path,
                t.doc_hash,
            ): t
            for t in tasks
        }
        for future in as_completed(future_map):
            task = future_map[future]
            try:
                doc = future.result()
                outcomes.append(ParseOutcome(task=task, document=doc))
            except Exception as exc:
                outcomes.append(
                    ParseOutcome(
                        task=task,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                    )
                )

    return outcomes
