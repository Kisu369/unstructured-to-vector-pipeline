"""FastAPI REST API and interactive observability dashboard for u2v."""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from u2v.config import PipelineSettings
from u2v.demo import seed_demo_repository
from u2v.pipeline import IngestionPipeline
from u2v.watcher import RepositoryWatcher

UI_INDEX_PATH = Path(__file__).resolve().parent.parent / "ui" / "index.html"
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class IngestRequest(BaseModel):
    force: bool = False
    dry_run: bool = False


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=6, ge=1, le=50)
    doc_type: str | None = None
    relative_path_prefix: str | None = None


def create_app(
    settings: PipelineSettings | None = None,
    *,
    pipeline: IngestionPipeline | None = None,
    start_watcher: bool = False,
) -> FastAPI:
    """Build configured FastAPI application with managed pipeline & optional watcher."""
    resolved_settings = settings or PipelineSettings()
    owns_pipeline = pipeline is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_pipeline = pipeline or IngestionPipeline(resolved_settings)
        app.state.pipeline = active_pipeline
        watcher: RepositoryWatcher | None = None
        if start_watcher:
            watcher = RepositoryWatcher(active_pipeline)
            watcher.start(run_initial_sync=True)
        app.state.watcher = watcher
        try:
            yield
        finally:
            if watcher is not None:
                watcher.stop()
            if owns_pipeline:
                active_pipeline.close()

    app = FastAPI(
        title="Unstructured-to-Vector Data Pipeline",
        version="0.1.0",
        description="AI Data Engineering ETL, PII Redaction, Incremental Hashing, and Qdrant RAG API",
        lifespan=lifespan,
    )

    def get_pipeline() -> IngestionPipeline:
        return app.state.pipeline

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        if not UI_INDEX_PATH.exists():
            return HTMLResponse("<h1>u2v API Running</h1>")
        return HTMLResponse(UI_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        p = get_pipeline()
        return {
            "status": "ok",
            "vector_backend": p.settings.vector_backend,
            "embedder_model": p.embedder.model_name,
            "watcher_active": app.state.watcher is not None,
        }

    @app.get("/api/stats")
    async def stats() -> dict[str, Any]:
        p = get_pipeline()
        return p.status_snapshot()

    @app.post("/api/ingest")
    async def trigger_ingest(req: IngestRequest) -> dict[str, Any]:
        p = get_pipeline()
        report = p.sync_repository(force=req.force, dry_run=req.dry_run, trigger="api")
        return report.model_dump()

    @app.post("/api/seed-demo")
    async def seed_demo_and_ingest() -> dict[str, Any]:
        p = get_pipeline()
        written = seed_demo_repository(p.settings.watch_dir)
        report = p.sync_repository(trigger="api_seed_demo")
        return {
            "seeded_files": [str(f.relative_to(p.settings.watch_dir)) for f in written],
            "report": report.model_dump(),
        }

    @app.post("/api/upload")
    async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
        p = get_pipeline()
        raw_name = Path(file.filename or "upload.txt").name
        safe_name = SAFE_NAME_RE.sub("_", raw_name).lstrip(".")
        if not safe_name:
            raise HTTPException(status_code=400, detail="Invalid filename.")

        ext = Path(safe_name).suffix.lower()
        allowed = {e.lower() for e in p.settings.supported_extensions}
        if ext not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported extension {ext!r}. Allowed: {sorted(allowed)}",
            )

        dest_dir = p.settings.watch_dir.resolve() / "uploads"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / safe_name
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        dest_path.write_bytes(content)

        report = p.ingest_single_file(dest_path, trigger="api_upload")
        return {"uploaded_path": f"uploads/{safe_name}", "report": report.model_dump()}

    @app.get("/api/documents")
    async def list_documents(include_deleted: bool = Query(False)) -> list[dict[str, Any]]:
        p = get_pipeline()
        docs = p.state_store.list_documents(include_deleted=include_deleted)
        return [d.model_dump() for d in docs]

    @app.get("/api/documents/{doc_id}/audit")
    async def document_audit(doc_id: str) -> dict[str, Any]:
        p = get_pipeline()
        doc = p.state_store.get_document(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        chunks = p.state_store.get_document_chunks(doc_id)
        pii_events = p.state_store.get_pii_audit_for_doc(doc_id)
        return {
            "document": doc.model_dump(),
            "chunks": chunks,
            "pii_audit": pii_events,
        }

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str) -> dict[str, Any]:
        p = get_pipeline()
        doc = p.state_store.get_document(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

        source_path = Path(doc.source_path)
        if source_path.exists():
            try:
                source_path.unlink()
            except OSError:
                pass
        p.vector_store.delete_by_doc_id(doc_id)
        removed_chunks = p.state_store.mark_document_deleted(doc_id, run_id="api_delete")
        return {"doc_id": doc_id, "status": "deleted", "chunks_deleted": removed_chunks}

    @app.get("/api/runs")
    async def list_runs(limit: int = Query(20, ge=1, le=100)) -> list[dict[str, Any]]:
        p = get_pipeline()
        return [r.model_dump() for r in p.state_store.list_runs(limit=limit)]

    @app.get("/api/dlq")
    async def list_dlq() -> list[dict[str, Any]]:
        p = get_pipeline()
        return [item.model_dump() for item in p.state_store.list_dlq()]

    @app.post("/api/dlq/replay")
    async def replay_dlq() -> dict[str, Any]:
        p = get_pipeline()
        return p.replay_dlq().model_dump()

    @app.post("/api/search")
    async def search(req: SearchRequest) -> dict[str, Any]:
        p = get_pipeline()
        hits = p.search(
            req.query,
            top_k=req.top_k,
            doc_type=req.doc_type or None,
            relative_path_prefix=req.relative_path_prefix or None,
        )
        return {"query": req.query, "count": len(hits), "results": [h.model_dump() for h in hits]}

    return app
