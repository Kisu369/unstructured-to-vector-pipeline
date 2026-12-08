"""Tests for automated PII redaction, checksum accuracy, and HMAC audit trails."""

from __future__ import annotations

from u2v.models import DocumentBlock, DocumentType, ParsedDocument
from u2v.pii import PIIRedactor


def test_redacts_common_pii_and_secrets_with_audit_hashes() -> None:
    redactor = PIIRedactor(mode="deterministic", audit_salt="test-salt")
    sample = (
        "Contact jane.doe@acme-corp.example or (415) 555-0142. "
        "SSN: 123-45-6789, Card: 4111-1111-1111-1111, "
        "IBAN: DE89370400440532013000, DOB: 1992-07-19, "
        "Host: 10.24.18.42, Key: sk-demo0123456789abcdefghij, AWS: AKIAIOSFODNN7EXAMPLE."
    )
    res = redactor.redact_text(sample)

    assert "jane.doe@acme-corp.example" not in res.redacted_text
    assert "415" not in res.redacted_text
    assert "123-45-6789" not in res.redacted_text
    assert "4111-1111-1111-1111" not in res.redacted_text
    assert "DE89370400440532013000" not in res.redacted_text
    assert "1992-07-19" not in res.redacted_text
    assert "10.24.18.42" not in res.redacted_text
    assert "sk-demo0123456789abcdefghij" not in res.redacted_text
    assert "AKIAIOSFODNN7EXAMPLE" not in res.redacted_text

    entity_types = {f.entity_type for f in res.findings}
    assert {
        "EMAIL",
        "PHONE",
        "SSN",
        "CREDIT_CARD",
        "IBAN",
        "DOB",
        "IP_ADDRESS",
        "API_KEY",
    }.issubset(entity_types)

    # Audit findings never store raw PII values
    serialized = str([f.model_dump() for f in res.findings])
    assert "jane.doe@acme-corp.example" not in serialized
    assert "123-45-6789" not in serialized
    assert "AKIAIOSFODNN7EXAMPLE" not in serialized


def test_luhn_and_version_guards_prevent_false_positives() -> None:
    redactor = PIIRedactor(mode="deterministic")
    # 4111-1111-1111-1112 fails Luhn; v2.14.1.0 is a software version
    clean_text = "Invoice #4111-1111-1111-1112 processed on release v2.14.1.0."
    res = redactor.redact_text(clean_text)

    assert res.total_redactions == 0
    assert res.redacted_text == clean_text


def test_pseudonymization_is_consistent_and_redacts_document_blocks() -> None:
    redactor = PIIRedactor(mode="deterministic", audit_salt="sec", pseudonymize=True)
    doc = ParsedDocument(
        doc_id="doc-1",
        source_path="/tmp/hr.md",
        relative_path="hr.md",
        doc_type=DocumentType.MARKDOWN,
        doc_hash="abc",
        file_size_bytes=100,
        title="Contact alice@example.com",
        blocks=[
            DocumentBlock(
                text="Email alice@example.com twice: alice@example.com",
                section_path="HR > alice@example.com",
            )
        ],
    )
    clean_doc, findings, total = redactor.redact_document(doc)
    assert total == 4
    assert "alice@example.com" not in clean_doc.title
    assert "alice@example.com" not in clean_doc.blocks[0].text
    assert "alice@example.com" not in clean_doc.blocks[0].section_path
    # Same input email maps to identical surrogate tag
    tokens = [w for w in clean_doc.blocks[0].text.split() if w.startswith("[EMAIL_")]
    assert len(tokens) == 2 and tokens[0] == tokens[1]
    assert findings[0].count == 4
