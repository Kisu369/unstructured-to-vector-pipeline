"""Tests for the FastAPI REST API, demo seeding, upload, PII-safe search, and audit endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from u2v.api.app import create_app


def test_api_end_to_end_seed_search_audit_upload_and_delete(make_pipeline) -> None:
    pipeline = make_pipeline()
    app = create_app(pipeline.settings, pipeline=pipeline, start_watcher=False)

    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "Unstructured-to-Vector Data Pipeline" in home.text

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # Seed demo PDFs, HTMLs, Markdown and ingest
        seed_resp = client.post("/api/seed-demo")
        assert seed_resp.status_code == 200
        seed_data = seed_resp.json()
        assert len(seed_data["seeded_files"]) == 5
        assert seed_data["report"]["files_processed"] == 5
        assert seed_data["report"]["pii_entities_redacted"] >= 8

        # Subsequent incremental sync skips all 5 files
        sync_resp = client.post("/api/ingest", json={"force": False, "dry_run": False})
        assert sync_resp.status_code == 200
        assert sync_resp.json()["files_skipped_unchanged"] == 5
        assert sync_resp.json()["chunks_embedded"] == 0

        # Search and verify PII was scrubbed before indexing
        search_resp = client.post(
            "/api/search",
            json={"query": "Social Security Number payroll tax vault", "top_k": 5},
        )
        assert search_resp.status_code == 200
        hits = search_resp.json()["results"]
        assert len(hits) >= 1
        combined_text = "\n".join(h["text"] for h in hits)
        assert "123-45-6789" not in combined_text
        assert "4111-1111-1111-1111" not in combined_text
        assert "[REDACTED_" in combined_text

        # Inspect document catalog and audit log
        docs = client.get("/api/documents").json()
        assert len(docs) == 5
        first_doc_id = docs[0]["doc_id"]
        audit = client.get(f"/api/documents/{first_doc_id}/audit")
        assert audit.status_code == 200
        assert len(audit.json()["chunks"]) >= 1

        # Upload a new HTML file
        upload = client.post(
            "/api/upload",
            files={
                "file": (
                    "advisory.html",
                    b"<html><body><h1>Advisory</h1><p>Reach sec@acme.example for patches.</p></body></html>",
                    "text/html",
                )
            },
        )
        assert upload.status_code == 200
        assert upload.json()["report"]["files_processed"] == 1
        assert upload.json()["report"]["pii_entities_redacted"] == 1

        # Delete document and verify tombstone cleanup
        del_resp = client.delete(f"/api/documents/{first_doc_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["status"] == "deleted"
