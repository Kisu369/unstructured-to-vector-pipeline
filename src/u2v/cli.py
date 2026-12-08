"""Command-line interface for the Unstructured-to-Vector pipeline (u2v)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from u2v.config import PipelineSettings
from u2v.demo import seed_demo_repository
from u2v.pipeline import IngestionPipeline
from u2v.watcher import RepositoryWatcher

app = typer.Typer(
    name="u2v",
    help="Unstructured-to-Vector AI Data Engineering Pipeline CLI",
    no_args_is_help=True,
)
dlq_app = typer.Typer(help="Inspect and replay Dead-Letter Queue failures.")
app.add_typer(dlq_app, name="dlq")
console = Console()


def _make_settings(
    *,
    repo_dir: Path | None = None,
    backend: str | None = None,
    embedder: str | None = None,
    workers: int | None = None,
) -> PipelineSettings:
    overrides: dict = {}
    if repo_dir is not None:
        overrides["watch_dir"] = repo_dir
    if backend is not None:
        overrides["vector_backend"] = backend
    if embedder is not None:
        overrides["embedder_provider"] = embedder
    if workers is not None:
        overrides["max_workers"] = workers
    return PipelineSettings(**overrides)


def _print_run_report(report) -> None:
    table = Table(title=f"ETL Run Summary ({report.run_id})", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Trigger / Status", f"{report.trigger} / {report.status}")
    table.add_row("Files Scanned", str(report.files_scanned))
    table.add_row("Skipped (Unchanged Hash)", str(report.files_skipped_unchanged))
    table.add_row("Files Processed", str(report.files_processed))
    table.add_row("Files Deleted (Tombstoned)", str(report.files_deleted))
    table.add_row("Files Failed (DLQ)", str(report.files_failed))
    table.add_row("Chunks Total", str(report.chunks_total))
    table.add_row("Chunks Embedded", str(report.chunks_embedded))
    table.add_row("Chunks Reused", str(report.chunks_reused))
    table.add_row("Chunks Deleted", str(report.chunks_deleted))
    table.add_row("PII Entities Redacted", str(report.pii_entities_redacted))
    table.add_row("Duration (ms)", f"{report.duration_ms:.2f}")
    console.print(table)


@app.command("seed-demo")
def seed_demo_cmd(
    repo_dir: Optional[Path] = typer.Option(
        None, "--dir", "-d", help="Directory to seed with demo PDFs, HTMLs, and Markdown."
    ),
    ingest_now: bool = typer.Option(
        False, "--ingest", help="Run incremental ingestion immediately after seeding."
    ),
    embedder: Optional[str] = typer.Option(
        None, "--embedder", help="Optional embedder override (fastembed|deterministic)."
    ),
) -> None:
    """Generate realistic sample PDFs and HTML documents with synthetic PII."""
    settings = _make_settings(repo_dir=repo_dir, embedder=embedder)
    paths = seed_demo_repository(settings.watch_dir)
    console.print(f"[green]Seeded {len(paths)} demo documents into[/green] {settings.watch_dir.resolve()}")
    for p in paths:
        console.print(f"  • {p.relative_to(settings.watch_dir)}")

    if ingest_now:
        pipeline = IngestionPipeline(settings)
        try:
            report = pipeline.sync_repository(trigger="seed_demo")
            _print_run_report(report)
        finally:
            pipeline.close()


@app.command("ingest")
def ingest_cmd(
    repo_dir: Optional[Path] = typer.Argument(
        None, help="Document repository path (defaults to U2V_WATCH_DIR)."
    ),
    workers: Optional[int] = typer.Option(None, "--workers", "-w", help="Parallel parser workers."),
    force: bool = typer.Option(False, "--force", "-f", help="Force re-parse and re-embed all files."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Plan incremental changes without writing."),
    backend: Optional[str] = typer.Option(None, "--backend", help="Vector backend: qdrant|memory|chromadb."),
    embedder: Optional[str] = typer.Option(None, "--embedder", help="Embedder: fastembed|deterministic|openai|gemini."),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output."),
) -> None:
    """Run an incremental parallel ETL sync over the document repository."""
    settings = _make_settings(
        repo_dir=repo_dir, backend=backend, embedder=embedder, workers=workers
    )
    pipeline = IngestionPipeline(settings)
    try:
        report = pipeline.sync_repository(force=force, dry_run=dry_run, trigger="cli")
        if as_json:
            console.print(report.model_dump_json(indent=2))
        else:
            _print_run_report(report)
    finally:
        pipeline.close()


@app.command("watch")
def watch_cmd(
    repo_dir: Optional[Path] = typer.Argument(
        None, help="Document repository path to monitor in real time."
    ),
    debounce: float = typer.Option(0.8, "--debounce", help="Debounce window in seconds."),
    reconcile: float = typer.Option(30.0, "--reconcile", help="Periodic reconciliation interval in seconds."),
    backend: Optional[str] = typer.Option(None, "--backend", help="Vector backend override."),
    embedder: Optional[str] = typer.Option(None, "--embedder", help="Embedder override."),
) -> None:
    """Monitor repository changes continuously and stream incremental updates to Qdrant."""
    settings = _make_settings(repo_dir=repo_dir, backend=backend, embedder=embedder)
    pipeline = IngestionPipeline(settings)

    def on_report(report) -> None:
        console.print(
            f"[cyan][{report.trigger}][/cyan] processed={report.files_processed} "
            f"skipped={report.files_skipped_unchanged} deleted={report.files_deleted} "
            f"failed={report.files_failed} embedded={report.chunks_embedded} "
            f"reused={report.chunks_reused} pii={report.pii_entities_redacted} "
            f"({report.duration_ms:.1f} ms)"
        )

    watcher = RepositoryWatcher(
        pipeline,
        debounce_seconds=debounce,
        reconcile_interval_seconds=reconcile,
        on_event_report=on_report,
    )
    console.print(
        Panel.fit(
            f"Watching [bold]{pipeline.settings.watch_dir.resolve()}[/bold]\n"
            f"Vector backend: {pipeline.settings.vector_backend} | "
            f"Embedder: {pipeline.embedder.model_name}",
            title="u2v Repository Monitor",
        )
    )
    try:
        watcher.serve_forever()
    finally:
        pipeline.close()


@app.command("query")
def query_cmd(
    text: str = typer.Argument(..., help="Semantic search query."),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results to return."),
    doc_type: Optional[str] = typer.Option(None, "--doc-type", help="Filter: pdf|html|markdown|text."),
    prefix: Optional[str] = typer.Option(None, "--prefix", help="Relative path prefix filter."),
    backend: Optional[str] = typer.Option(None, "--backend", help="Vector backend override."),
    embedder: Optional[str] = typer.Option(None, "--embedder", help="Embedder override."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON results."),
) -> None:
    """Query indexed vector chunks with optional metadata filtering."""
    settings = _make_settings(backend=backend, embedder=embedder)
    pipeline = IngestionPipeline(settings)
    try:
        hits = pipeline.search(
            text, top_k=top_k, doc_type=doc_type, relative_path_prefix=prefix
        )
        if as_json:
            console.print(json.dumps([h.model_dump() for h in hits], indent=2))
            return
        if not hits:
            console.print("[yellow]No matching chunks found.[/yellow]")
            return
        for idx, hit in enumerate(hits, start=1):
            pages = f" | pages={hit.page_numbers}" if hit.page_numbers else ""
            header = (
                f"#{idx} score={hit.score:.4f} | {hit.relative_path} "
                f"[{hit.doc_type}] | section={hit.section_path}{pages}"
            )
            console.print(Panel(hit.text, title=header, border_style="blue"))
    finally:
        pipeline.close()


@app.command("status")
def status_cmd(
    backend: Optional[str] = typer.Option(None, "--backend", help="Vector backend override."),
    embedder: Optional[str] = typer.Option(None, "--embedder", help="Embedder override."),
) -> None:
    """Display pipeline catalog, vector index, and PII redaction telemetry."""
    settings = _make_settings(backend=backend, embedder=embedder)
    pipeline = IngestionPipeline(settings)
    try:
        snap = pipeline.status_snapshot()
        console.print(Panel.fit(json.dumps(snap, indent=2), title="Pipeline Status"))
    finally:
        pipeline.close()


@dlq_app.command("list")
def dlq_list_cmd() -> None:
    """List pending failed documents in the dead-letter queue."""
    settings = PipelineSettings()
    pipeline = IngestionPipeline(settings)
    try:
        items = pipeline.state_store.list_dlq()
        if not items:
            console.print("[green]Dead-letter queue is empty.[/green]")
            return
        table = Table(title="Dead-Letter Queue")
        table.add_column("File")
        table.add_column("Stage")
        table.add_column("Error Type")
        table.add_column("Retries")
        table.add_column("Message")
        for it in items:
            table.add_row(
                it.relative_path,
                it.error_stage,
                it.error_type,
                str(it.retry_count),
                it.error_message[:120],
            )
        console.print(table)
    finally:
        pipeline.close()


@dlq_app.command("replay")
def dlq_replay_cmd() -> None:
    """Retry all pending failed documents in the dead-letter queue."""
    settings = PipelineSettings()
    pipeline = IngestionPipeline(settings)
    try:
        report = pipeline.replay_dlq()
        _print_run_report(report)
    finally:
        pipeline.close()


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", help="Bind port."),
    watch: bool = typer.Option(True, "--watch/--no-watch", help="Run live watcher in background."),
    repo_dir: Optional[Path] = typer.Option(None, "--dir", "-d", help="Monitored repository path."),
    backend: Optional[str] = typer.Option(None, "--backend", help="Vector backend override."),
    embedder: Optional[str] = typer.Option(None, "--embedder", help="Embedder override."),
) -> None:
    """Start the FastAPI observability & semantic search web server."""
    from u2v.api.app import create_app

    settings = _make_settings(repo_dir=repo_dir, backend=backend, embedder=embedder)
    fastapi_app = create_app(settings, start_watcher=watch)
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
