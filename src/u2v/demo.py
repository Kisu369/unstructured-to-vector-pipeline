"""Synthetic enterprise PDF/HTML/Markdown corpus generator for quickstarts and demos."""

from __future__ import annotations

from pathlib import Path

import pymupdf


def _write_pdf(path: Path, title: str, pages: list[list[tuple[str, str]]]) -> None:
    """Create a multi-page structured PDF using PyMuPDF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    doc.set_metadata({"title": title, "author": "Acme AI Data Platform"})

    for sections in pages:
        page = doc.new_page(width=612, height=792)
        y = 56.0
        for heading, body in sections:
            if y > 690:
                page = doc.new_page(width=612, height=792)
                y = 56.0
            page.insert_text((50, y), heading, fontsize=15, fontname="helv", color=(0.1, 0.15, 0.3))
            y += 24.0
            rect = pymupdf.Rect(50, y, 562, 740)
            rc = page.insert_textbox(
                rect,
                body,
                fontsize=10.5,
                fontname="helv",
                lineheight=1.35,
            )
            # Estimate consumed vertical height roughly by line count
            approx_lines = max(2, len(body) // 78 + body.count("\n") + 2)
            y += min(260.0, approx_lines * 15.0 + 16.0)
            _ = rc

    doc.save(str(path))
    doc.close()


def seed_demo_repository(target_dir: Path, *, overwrite: bool = True) -> list[Path]:
    """Populate `target_dir` with realistic PDFs, HTML pages, and Markdown notes."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    onboarding_pdf = target_dir / "policies" / "employee_onboarding_2026.pdf"
    if overwrite or not onboarding_pdf.exists():
        _write_pdf(
            onboarding_pdf,
            "Employee Onboarding and Security Handbook 2026",
            pages=[
                [
                    (
                        "1. Identity Verification and HR Intake",
                        "All new hires complete identity onboarding through the People Operations portal. "
                        "Primary HR coordinator is jane.doe@acme-corp.example and backup desk phone is (415) 555-0142. "
                        "Payroll tax enrollment records must never expose raw Social Security Numbers such as 123-45-6789 "
                        "inside vector search indexes or downstream LLM prompt logs. "
                        "Employees verify corporate expense cards (for example test card 4111-1111-1111-1111) "
                        "solely within the encrypted ERP vault rather than unstructured wiki exports.",
                    ),
                    (
                        "2. Zero-Trust Engineering Access",
                        "Engineering laptops require full-disk encryption, hardware MFA keys, and SSO via Okta. "
                        "Developers receive scoped sandbox access on day one while production database roles require "
                        "explicit peer review and time-bound elevation through the access control broker. "
                        "All telemetry pipelines strip personal identifiers prior to indexing internal knowledge bases.",
                    ),
                ],
                [
                    (
                        "3. Benefits Enrollment and Relocation Reimbursement",
                        "Full-time staff select medical, dental, and retirement contribution elections within thirty days. "
                        "Relocation stipends are disbursed via direct deposit after expense receipt approval. "
                        "For escalated benefits tickets, contact benefits-support@acme-corp.example or call +1-415-555-0198. "
                        "Automated RAG assistants answer general coverage eligibility questions without revealing individual claims.",
                    ),
                ],
            ],
        )
        written.append(onboarding_pdf)

    arch_pdf = target_dir / "architecture" / "rag_vector_etl_spec.pdf"
    if overwrite or not arch_pdf.exists():
        _write_pdf(
            arch_pdf,
            "Enterprise RAG Unstructured-to-Vector ETL Specification",
            pages=[
                [
                    (
                        "1. Incremental Content-Hash Architecture",
                        "Traditional batch RAG jobs waste GPU and API budget by re-embedding entire repositories on every run. "
                        "Our ingestion platform computes streaming SHA-256 digests at both file and semantic-chunk granularity, "
                        "paired with a transform configuration fingerprint. "
                        "When a PDF or HTML page is unchanged, the scheduler skips parsing and embedding completely, "
                        "reducing incremental sync latency by more than ninety percent.",
                    ),
                    (
                        "2. Semantic Chunking and Hybrid Retrieval",
                        "Documents are first segmented along structural heading breadcrumbs and page boundaries. "
                        "Adjacent sentence windows are scored for lexical cohesion so chunk splits align with real topic shifts "
                        "rather than arbitrary fixed token offsets. "
                        "Vectors are indexed in Qdrant with keyword payload indexes on doc_type, relative_path, and section_path. "
                        "Internal ingestion workers run on private subnet node 10.24.18.42 and report alerts to infra-oncall@acme-corp.example.",
                    ),
                ],
                [
                    (
                        "3. Dead-Letter Queue and Tombstone Consistency",
                        "Corrupt PDFs or malformed HTML documents are isolated into a SQLite dead-letter queue with retry counters "
                        "so one bad artifact never stalls a repository-wide ETL batch. "
                        "When source documents are removed from the monitored repository, reconciliation deletes orphaned vector points "
                        "from Qdrant to prevent stale hallucinations in retrieval responses.",
                    ),
                ],
            ],
        )
        written.append(arch_pdf)

    incident_html = target_dir / "runbooks" / "incident_response_playbook.html"
    incident_html.parent.mkdir(parents=True, exist_ok=True)
    if overwrite or not incident_html.exists():
        incident_html.write_text(
            """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Production Incident Response Playbook</title>
  <meta name="description" content="On-call escalation, SLA targets, and credential rotation procedures.">
  <script>console.log("navigation analytics tracker should be stripped");</script>
  <style>body { font-family: sans-serif; }</style>
</head>
<body>
  <header>
    <nav><a href="/">Home</a> | <a href="/docs">Docs</a> | <a href="/login">Sign In</a></nav>
  </header>
  <main>
    <h1>Production Incident Response Playbook</h1>
    <p>This runbook defines severity classification, triage ownership, and containment steps for data pipeline incidents.</p>

    <h2>Severity Tiers and SLA Targets</h2>
    <table>
      <thead><tr><th>Severity</th><th>Response SLA</th><th>Escalation Channel</th></tr></thead>
      <tbody>
        <tr><td>SEV-1</td><td>15 minutes</td><td>PagerDuty Primary + VP Engineering</td></tr>
        <tr><td>SEV-2</td><td>1 hour</td><td>Platform On-Call Rotation</td></tr>
        <tr><td>SEV-3</td><td>Next business day</td><td>Engineering Triage Queue</td></tr>
      </tbody>
    </table>

    <h2>Credential Exposure Containment</h2>
    <p>If a developer accidentally commits a secret token such as sk-demo0123456789abcdefghij or AWS key AKIAIOSFODNN7EXAMPLE,
    the automated PII redaction stage masks the secret before vector embedding.</p>
    <p>Immediately revoke compromised credentials and notify security-ops@acme-corp.example with the run ID and audit digest.</p>

    <h3>Vector Index Recovery</h3>
    <ul>
      <li>Inspect failed artifacts in the dead-letter queue using the u2v dlq list command.</li>
      <li>Verify Qdrant collection health and point count parity against the SQLite manifest.</li>
      <li>Replay resolved files incrementally without re-embedding clean documents.</li>
    </ul>
  </main>
  <footer>Copyright 2026 Acme Platform Engineering. Internal navigation links should be ignored.</footer>
</body>
</html>
""",
            encoding="utf-8",
        )
        written.append(incident_html)

    gdpr_html = target_dir / "compliance" / "gdpr_data_retention.html"
    gdpr_html.parent.mkdir(parents=True, exist_ok=True)
    if overwrite or not gdpr_html.exists():
        gdpr_html.write_text(
            """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>GDPR and Enterprise Data Retention Standard</title>
</head>
<body>
  <nav>Sidebar menu item 1 | Sidebar menu item 2</nav>
  <article>
    <h1>GDPR and Enterprise Data Retention Standard</h1>
    <h2>Automated PII Scrubbing Controls</h2>
    <p>Before unstructured customer communications enter semantic search collections, all personal identifiers must be scrubbed.
    For example, European IBAN references such as DE89370400440532013000 and customer records showing DOB: 1992-07-19
    are replaced with typed redaction placeholders while preserving an HMAC-hashed audit trail.</p>

    <h2>Right to Erasure and Tombstone Propagation</h2>
    <p>When a source document is purged from the document repository due to a legal deletion request, the pipeline reconciler
    removes every associated chunk vector from Qdrant and marks the catalog record deleted within one sync cycle.</p>
    <p>Compliance auditors can query dpo-office@acme-corp.example or review the SQLite audit summary for verification.</p>
  </article>
  <footer>Confidential - Do Not Distribute Outside Company</footer>
</body>
</html>
""",
            encoding="utf-8",
        )
        written.append(gdpr_html)

    notes_md = target_dir / "notes" / "release_notes_q4.md"
    notes_md.parent.mkdir(parents=True, exist_ok=True)
    if overwrite or not notes_md.exists():
        notes_md.write_text(
            """# Q4 AI Data Platform Release Notes

## Vector Pipeline Upgrades
- Added parallel PDF and HTML parsing workers with dead-letter queue isolation.
- Introduced chunk-level SHA-256 diffing so partial edits only re-embed modified semantic sections.
- Integrated FastEmbed local ONNX inference (BAAI/bge-small-en-v1.5) alongside Qdrant payload filtering.

## Security Hardening
- Luhn-validated credit card matching prevents false-positive masking of invoice and build IDs.
- Audit records store salted HMAC digests instead of raw PII strings.
""",
            encoding="utf-8",
        )
        written.append(notes_md)

    return written
