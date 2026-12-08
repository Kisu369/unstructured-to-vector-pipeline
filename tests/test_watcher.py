"""Tests for real-time watchdog repository monitoring and debounced upserts/deletes."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from u2v.models import RunReport
from u2v.watcher import RepositoryWatcher


def test_watcher_ingests_created_file_and_cleans_up_on_delete(make_pipeline) -> None:
    pipeline = make_pipeline(watch_debounce_seconds=0.15, reconcile_interval_seconds=60.0)
    inbox = pipeline.settings.watch_dir
    inbox.mkdir(parents=True, exist_ok=True)

    events: list[RunReport] = []
    event_signal = threading.Event()

    def on_report(rep: RunReport) -> None:
        events.append(rep)
        if rep.trigger in ("watcher", "watcher_delete"):
            event_signal.set()

    watcher = RepositoryWatcher(
        pipeline,
        debounce_seconds=0.15,
        reconcile_interval_seconds=60.0,
        on_event_report=on_report,
    )
    watcher.start(run_initial_sync=True)
    try:
        # Give macOS FSEvents observer a moment to attach
        time.sleep(0.3)
        live_html = inbox / "live_note.html"
        live_html.write_text(
            "<html><body><h1>Live Watch</h1><p>Real-time ingestion works seamlessly.</p></body></html>",
            encoding="utf-8",
        )
        assert event_signal.wait(timeout=5.0), "Watcher did not process created file in time"
        assert pipeline.vector_store.collection_stats()["points_count"] >= 1

        event_signal.clear()
        live_html.unlink()
        assert event_signal.wait(timeout=5.0), "Watcher did not process deleted file in time"
        assert pipeline.vector_store.collection_stats()["points_count"] == 0
    finally:
        watcher.stop()
