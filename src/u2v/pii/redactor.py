"""Hybrid PII redaction engine combining deterministic validators with optional Presidio NER."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from u2v.hashing import hmac_pii_value
from u2v.models import DocumentBlock, PIIFinding, ParsedDocument, RedactionResult


def _luhn_valid(digits: str) -> bool:
    """Return True if digit string passes Luhn mod-10 checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    if len(set(digits)) == 1:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _iban_valid(candidate: str) -> bool:
    """Validate IBAN using ISO 13616 mod-97 check."""
    cleaned = candidate.replace(" ", "").upper()
    if len(cleaned) < 15 or len(cleaned) > 34:
        return False
    rearranged = cleaned[4:] + cleaned[:4]
    numeric = "".join(str(ord(c) - 55) if c.isalpha() else c for c in rearranged)
    try:
        return int(numeric) % 97 == 1
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class _SpanMatch:
    start: int
    end: int
    entity_type: str
    detector: str
    priority: int
    confidence: float
    raw_value: str


# Ordered highest-priority rules first
_REGEX_RULES: tuple[tuple[str, re.Pattern[str], int], ...] = (
    (
        "API_KEY",
        re.compile(
            r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
            r"|\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{35})\b"
            r"|(?i:\bBearer\s+)[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\b"
        ),
        100,
    ),
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        95,
    ),
    (
        "SSN",
        re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
        92,
    ),
    (
        "CREDIT_CARD",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{1,7}\b|\b\d{13,19}\b"),
        90,
    ),
    (
        "IBAN",
        re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
        88,
    ),
    (
        "PHONE",
        re.compile(
            r"(?<!\d)(?:\+\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\d)"
        ),
        80,
    ),
    (
        "DOB",
        re.compile(
            r"(?i)\b(?:DOB|Date of Birth|Birthdate)\s*[:\-]\s*"
            r"(\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b"
        ),
        78,
    ),
    (
        "IP_ADDRESS",
        re.compile(
            r"(?<![vV\d.])\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b(?![.\d])"
        ),
        70,
    ),
)


class PIIRedactor:
    """Detects and masks PII before text reaches embeddings or vector payloads."""

    def __init__(
        self,
        *,
        mode: Literal["hybrid", "deterministic", "presidio", "off"] = "hybrid",
        audit_salt: str = "u2v-default-salt-change-in-prod",
        pseudonymize: bool = False,
    ) -> None:
        self.mode = mode
        self.audit_salt = audit_salt
        self.pseudonymize = pseudonymize
        self._presidio_analyzer = None
        self._presidio_available = False

        if mode in ("hybrid", "presidio"):
            self._try_init_presidio(strict=(mode == "presidio"))

    def _try_init_presidio(self, *, strict: bool) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore

            self._presidio_analyzer = AnalyzerEngine()
            self._presidio_available = True
        except Exception as exc:
            self._presidio_analyzer = None
            self._presidio_available = False
            if strict:
                raise RuntimeError(
                    "Presidio mode requested, but presidio-analyzer/spaCy model is unavailable. "
                    "Install optional extra `.[pii-ner]` and `python -m spacy download en_core_web_sm`."
                ) from exc

    @property
    def presidio_active(self) -> bool:
        return self._presidio_available

    def _mask_for(self, entity_type: str, value_hmac: str) -> str:
        if self.pseudonymize:
            return f"[{entity_type}_{value_hmac[:6]}]"
        return f"[REDACTED_{entity_type}]"

    def _collect_regex_matches(self, text: str) -> list[_SpanMatch]:
        matches: list[_SpanMatch] = []
        for entity_type, pattern, priority in _REGEX_RULES:
            for match in pattern.finditer(text):
                raw = match.group(0).strip()
                start, end = match.span()
                if entity_type == "CREDIT_CARD":
                    digits = re.sub(r"[^0-9]", "", raw)
                    if not _luhn_valid(digits):
                        continue
                elif entity_type == "IBAN":
                    if not _iban_valid(raw):
                        continue
                elif entity_type == "DOB":
                    start, end = match.span(1)
                    raw = match.group(1)
                matches.append(
                    _SpanMatch(
                        start=start,
                        end=end,
                        entity_type=entity_type,
                        detector="regex+checksum",
                        priority=priority,
                        confidence=0.98,
                        raw_value=text[start:end],
                    )
                )
        return matches

    def _collect_presidio_matches(self, text: str) -> list[_SpanMatch]:
        if not self._presidio_available or self._presidio_analyzer is None:
            return []
        try:
            results = self._presidio_analyzer.analyze(
                text=text,
                language="en",
                entities=[
                    "PERSON",
                    "PHONE_NUMBER",
                    "EMAIL_ADDRESS",
                    "CREDIT_CARD",
                    "US_SSN",
                    "US_PASSPORT",
                    "IP_ADDRESS",
                ],
            )
        except Exception:
            return []

        entity_map = {
            "PHONE_NUMBER": "PHONE",
            "EMAIL_ADDRESS": "EMAIL",
            "US_SSN": "SSN",
        }
        matches: list[_SpanMatch] = []
        for r in results:
            if r.score < 0.65:
                continue
            mapped_type = entity_map.get(r.entity_type, r.entity_type)
            matches.append(
                _SpanMatch(
                    start=r.start,
                    end=r.end,
                    entity_type=mapped_type,
                    detector="presidio",
                    priority=65,
                    confidence=round(float(r.score), 3),
                    raw_value=text[r.start : r.end],
                )
            )
        return matches

    @staticmethod
    def _resolve_overlaps(matches: list[_SpanMatch]) -> list[_SpanMatch]:
        if not matches:
            return []
        ordered = sorted(
            matches,
            key=lambda m: (-m.priority, -(m.end - m.start), m.start),
        )
        accepted: list[_SpanMatch] = []
        for cand in ordered:
            overlaps = any(
                not (cand.end <= ex.start or cand.start >= ex.end) for ex in accepted
            )
            if not overlaps:
                accepted.append(cand)
        return sorted(accepted, key=lambda m: m.start)

    def redact_text(self, text: str) -> RedactionResult:
        """Redact PII spans in text and return redacted output plus hashed audit records."""
        if self.mode == "off" or not text:
            return RedactionResult(redacted_text=text, engines_used=["off"])

        engines_used: list[str] = []
        candidates: list[_SpanMatch] = []

        if self.mode in ("hybrid", "deterministic"):
            engines_used.append("regex+checksum")
            candidates.extend(self._collect_regex_matches(text))

        if self.mode in ("hybrid", "presidio") and self._presidio_available:
            engines_used.append("presidio")
            candidates.extend(self._collect_presidio_matches(text))

        resolved = self._resolve_overlaps(candidates)
        if not resolved:
            return RedactionResult(redacted_text=text, engines_used=engines_used)

        out_parts: list[str] = []
        cursor = 0
        aggregated: dict[tuple[str, str, str], PIIFinding] = {}

        for span in resolved:
            out_parts.append(text[cursor : span.start])
            val_hmac = hmac_pii_value(span.raw_value, self.audit_salt)
            masked = self._mask_for(span.entity_type, val_hmac)
            out_parts.append(masked)
            cursor = span.end

            key = (span.entity_type, span.detector, val_hmac)
            if key in aggregated:
                aggregated[key].count += 1
            else:
                aggregated[key] = PIIFinding(
                    entity_type=span.entity_type,
                    detector=span.detector,
                    count=1,
                    masked_token=masked,
                    value_hmac=val_hmac,
                    confidence=span.confidence,
                )

        out_parts.append(text[cursor:])
        findings = list(aggregated.values())
        return RedactionResult(
            redacted_text="".join(out_parts),
            findings=findings,
            total_redactions=len(resolved),
            engines_used=engines_used,
        )

    def redact_document(
        self, document: ParsedDocument
    ) -> tuple[ParsedDocument, list[PIIFinding], int]:
        """Redact title, section breadcrumbs, and body blocks of a ParsedDocument."""
        if self.mode == "off":
            return document, [], 0

        merged_findings: dict[tuple[str, str, str], PIIFinding] = {}
        total_count = 0

        def merge_result(res: RedactionResult) -> None:
            nonlocal total_count
            total_count += res.total_redactions
            for f in res.findings:
                key = (f.entity_type, f.detector, f.value_hmac)
                if key in merged_findings:
                    merged_findings[key].count += f.count
                else:
                    merged_findings[key] = f.model_copy()

        title_res = self.redact_text(document.title)
        merge_result(title_res)

        clean_blocks: list[DocumentBlock] = []
        for blk in document.blocks:
            text_res = self.redact_text(blk.text)
            merge_result(text_res)
            sec_res = self.redact_text(blk.section_path)
            merge_result(sec_res)
            clean_blocks.append(
                blk.model_copy(
                    update={
                        "text": text_res.redacted_text,
                        "section_path": sec_res.redacted_text,
                    }
                )
            )

        redacted_doc = document.model_copy(
            update={
                "title": title_res.redacted_text,
                "blocks": clean_blocks,
            }
        )
        return redacted_doc, list(merged_findings.values()), total_count
