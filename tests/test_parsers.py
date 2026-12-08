"""Tests for PDF, HTML, Markdown parsing and parallel worker error isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import create_sample_pdf
from u2v.hashing import make_doc_id, sha256_file
from u2v.models import DocumentType
from u2v.parsers import ParseError, parse_document_file, parse_files_parallel
from u2v.parsers.pool import ParseTask


def test_pdf_parser_extracts_pages_headings_and_metadata(tmp_path: Path) -> None:
    pdf_path = create_sample_pdf(
        tmp_path / "arch.pdf",
        "Architecture Guide",
        pages=[
            (
                "1. Ingestion Layer",
                "Streaming files enter the monitored inbox directory and undergo SHA-256 hashing.",
            ),
            (
                "2. Retrieval Layer",
                "Qdrant stores normalized vectors alongside keyword payload indexes for sub-10ms filtering.",
            ),
        ],
    )
    doc = parse_document_file(
        pdf_path,
        doc_id=make_doc_id("arch.pdf"),
        relative_path="arch.pdf",
        doc_hash=sha256_file(pdf_path),
    )

    assert doc.doc_type == DocumentType.PDF
    assert doc.title == "Architecture Guide"
    assert doc.page_count == 2
    assert len(doc.blocks) >= 2
    assert doc.blocks[0].page_number == 1
    assert "Ingestion Layer" in doc.blocks[0].section_path
    assert any(b.page_number == 2 and "Qdrant" in b.text for b in doc.blocks)


def test_html_parser_strips_boilerplate_and_keeps_tables(tmp_path: Path) -> None:
    html_path = tmp_path / "runbook.html"
    html_path.write_text(
        """<!DOCTYPE html>
<html>
<head>
  <title>Incident Playbook</title>
  <script>var secretTracker = "DROP_ME";</script>
  <style>.hidden { display: none; }</style>
</head>
<body>
  <nav>Top Nav Link 1 | Top Nav Link 2</nav>
  <main>
    <h1>Incident Playbook</h1>
    <h2>Escalation Policy</h2>
    <p>Page the primary engineer within fifteen minutes for SEV-1 outages.</p>
    <table>
      <tr><th>Tier</th><th>SLA</th></tr>
      <tr><td>SEV-1</td><td>15m</td></tr>
    </table>
  </main>
  <footer>Copyright 2026 Boilerplate Footer</footer>
</body>
</html>""",
        encoding="utf-8",
    )
    doc = parse_document_file(
        html_path,
        doc_id=make_doc_id("runbook.html"),
        relative_path="runbook.html",
        doc_hash=sha256_file(html_path),
    )

    joined = "\n".join(b.text for b in doc.blocks)
    assert doc.doc_type == DocumentType.HTML
    assert doc.title == "Incident Playbook"
    assert "DROP_ME" not in joined
    assert "Top Nav Link" not in joined
    assert "Boilerplate Footer" not in joined
    assert "SEV-1 | 15m" in joined
    assert any("Escalation Policy" in b.section_path for b in doc.blocks)


def test_corrupt_pdf_raises_parse_error(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a real pdf binary stream")
    with pytest.raises(ParseError):
        parse_document_file(
            bad_pdf,
            doc_id=make_doc_id("corrupt.pdf"),
            relative_path="corrupt.pdf",
            doc_hash=sha256_file(bad_pdf),
        )


def test_parallel_pool_isolates_corrupt_file_from_valid_batch(tmp_path: Path) -> None:
    good_html = tmp_path / "ok.html"
    good_html.write_text("<html><body><h1>Title</h1><p>Valid body text.</p></body></html>")
    good_pdf = create_sample_pdf(
        tmp_path / "ok.pdf", "Valid PDF", [("Overview", "Parallel workers parse cleanly.")]
    )
    bad_pdf = tmp_path / "broken.pdf"
    bad_pdf.write_bytes(b"%PDF-corrupted")

    tasks = [
        ParseTask(p, make_doc_id(p.name), p.name, sha256_file(p))
        for p in (good_html, good_pdf, bad_pdf)
    ]
    outcomes = parse_files_parallel(tasks, max_workers=3, mode="thread")

    ok_names = {o.task.relative_path for o in outcomes if o.ok}
    failed_names = {o.task.relative_path for o in outcomes if not o.ok}
    assert ok_names == {"ok.html", "ok.pdf"}
    assert failed_names == {"broken.pdf"}
