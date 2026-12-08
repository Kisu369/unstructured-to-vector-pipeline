"""Real-time watchdog filesystem monitor with event debouncing and reconciliation."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from u2v.models import RunReport
from u2v.pipeline import IngestionPipeline

logger = logging.getLogger("u2v.watcher")


class _DebouncedEventHandler(FileSystemEventHandler):
    """Collects filesystem events and collapses rapid bursts per path."""

    def __init__(
        self,
        *,
        supported_extensions: set[str],
        pending: dict[Path, tuple[str, float]],
        lock: threading.Lock,
    ) -> None:
        super().__init__()
        self._exts = supported_extensions
        self._pending = pending
        self._lock = lock

    def _accept(self, raw_path: str) -> Path | None:
        path = Path(raw_path).resolve()
        if any(part.startswith(".") for part in path.parts):
            return None
        if path.suffix.lower() not in self._exts:
            return None
        return path

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        if path := self._accept(event.src_path):
            with self._lock:
                self._pending[path] = ("upsert", time.monotonic())

    def on_modified(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        if path := self._accept(event.src_path):
            with self._lock:
                self._pending[path] = ("upsert", time.monotonic())

    def on_deleted(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        if path := self._accept(event.src_path):
            with self._lock:
                self._pending[path] = ("delete", time.monotonic())

    def on_moved(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        if src := self._accept(event.src_path):
            with self._lock:
                self._pending[src] = ("delete", time.monotonic())
        if dest_raw := getattr(event, "dest_path", None):
            if dest := self._accept(dest_raw):
                with self._lock:
                    self._pending[dest] = ("upsert", time.monotonic())


class RepositoryWatcher:
    """Monitors a document repository for creations, updates, moves, and deletions."""

    def __init__(
        self,
        pipeline: IngestionPipeline,
        *,
        repo_dir: Path | None = None,
        debounce_seconds: float | None = None,
        reconcile_interval_seconds: float | None = None,
        on_event_report: Callable[[RunReport], None] | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.repo_dir = Path(repo_dir or pipeline.settings.watch_dir).resolve()
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        self.debounce_seconds = (
            debounce_seconds
            if debounce_seconds is not None
            else pipeline.settings.watch_debounce_seconds
        )
        self.reconcile_interval_seconds = (
            reconcile_interval_seconds
            if reconcile_interval_seconds is not None
            else pipeline.settings.reconcile_interval_seconds
        )
        self.on_event_report = on_event_report

        self._pending: dict[Path, tuple[str, float]] = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._observer: Observer | None = None
        self._worker_thread: threading.Thread | None = None

    def start(self, *, run_initial_sync: bool = True) -> None:
        if run_initial_sync:
            report = self.pipeline.sync_repository(
                self.repo_dir, trigger="watcher_initial"
            )
            if self.on_event_report:
                self.on_event_report(report)

        exts = {ext.lower() for ext in self.pipeline.settings.supported_extensions}
        handler = _DebouncedEventHandler(
            supported_extensions=exts,
            pending=self._pending,
            lock=self._lock,
        )
        self._observer = Observer()
        self._observer.schedule(handler, str(self.repo_dir), recursive=True)
        self._observer.start()

        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._event_loop,
            name="u2v-watcher-worker",
            daemon=True,
        )
        self._worker_thread.start()

    def _flush_due_events(self) -> None:
        now = time.monotonic()
        ready: list[tuple[Path, str]] = []
        with self._lock:
            for path, (action, ts) in list(self._pending.items()):
                if now - ts >= self.debounce_seconds:
                    ready.append((path, action))
                    del self._pending[path]

        for path, action in ready:
            try:
                if action == "delete" or not path.exists():
                    report = self.pipeline.handle_deleted_file(
                        path, repo_dir=self.repo_dir
                    )
                else:
                    report = self.pipeline.ingest_single_file(
                        path, repo_dir=self.repo_dir, trigger="watcher"
                    )
                if self.on_event_report:
                    self.on_event_report(report)
            except Exception:
                logger.exception("Watcher failed processing %s (%s)", path, action)

    def _event_loop(self) -> None:
        last_reconcile = time.monotonic()
        while not self._stop_event.is_set():
            self._flush_due_events()
            now = time.monotonic()
            if now - last_reconcile >= self.reconcile_interval_seconds:
                try:
                    report = self.pipeline.sync_repository(
                        self.repo_dir, trigger="watcher_reconcile"
                    )
                    if self.on_event_report and (
                        report.files_processed
                        or report.files_deleted
                        or report.files_failed
                    ):
                        self.on_event_report(report)
                except Exception:
                    logger.exception("Periodic reconciliation sweep failed")
                last_reconcile = now
            self._stop_event.wait(timeout=0.2)

    def stop(self) -> None:
        self._stop_event.set()
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=5.0)
            self._observer = None
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None

    def serve_forever(self) -> None:
        """Blocking loop until KeyboardInterrupt."""
        self.start(run_initial_sync=True)
        try:
            while not self._stop_event.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()
