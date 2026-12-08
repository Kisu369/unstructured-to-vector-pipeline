"""PyMuPDF-powered PDF parser preserving page numbers and heading hierarchy."""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import pymupdf

from u2v.models import DocumentBlock, DocumentType, ParsedDocument
from u2v.parsers.base import ParseError


def _clean_whitespace(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


class PdfParser:
    """Extracts structured text blocks, headings, and page metadata from PDFs."""

    def parse(
        self,
        path: Path,
        *,
        doc_id: str,
        relative_path: str,
        doc_hash: str,
    ) -> ParsedDocument:
        started = time.perf_counter()
        if not path.exists():
            raise ParseError(f"PDF file does not exist: {path}")

        try:
            doc = pymupdf.open(str(path))
        except Exception as exc:
            raise ParseError(f"Failed to open PDF {path.name}: {exc}") from exc

        try:
            if doc.is_encrypted and not doc.authenticate(""):
                raise ParseError(f"Encrypted PDF cannot be read without password: {path.name}")

            blocks: list[DocumentBlock] = []
            font_sizes: list[float] = []
            raw_spans_by_page: list[tuple[int, list[tuple[str, float, bool]]]] = []

            for page_idx in range(len(doc)):
                page = doc[page_idx]
                page_dict = page.get_text("dict", sort=True)
                page_lines: list[tuple[str, float, bool]] = []
                for block in page_dict.get("blocks", []):
                    if block.get("type") != 0:
                        continue
                    for line in block.get("lines", []):
                        spans = line.get("spans", [])
                        if not spans:
                            continue
                        line_text = "".join(s.get("text", "") for s in spans).strip()
                        if not line_text:
                            continue
                        sizes = [float(s.get("size", 11.0)) for s in spans if s.get("text", "").strip()]
                        avg_size = sum(sizes) / len(sizes) if sizes else 11.0
                        is_bold = any(bool(int(s.get("flags", 0)) & 16) for s in spans)
                        font_sizes.append(avg_size)
                        page_lines.append((line_text, avg_size, is_bold))
                raw_spans_by_page.append((page_idx + 1, page_lines))

            body_font_size = statistics.median(font_sizes) if font_sizes else 11.0
            heading_threshold = body_font_size * 1.16

            current_section = "Introduction"
            buffer: list[str] = []
            buffer_page: int | None = None

            def flush_buffer() -> None:
                nonlocal buffer, buffer_page
                joined = _clean_whitespace("\n".join(buffer))
                if joined:
                    blocks.append(
                        DocumentBlock(
                            text=joined,
                            section_path=current_section,
                            heading_level=0,
                            page_number=buffer_page,
                            block_type="paragraph",
                        )
                    )
                buffer = []

            for page_num, page_lines in raw_spans_by_page:
                if buffer_page is None:
                    buffer_page = page_num
                for line_text, avg_size, is_bold in page_lines:
                    looks_like_heading = (
                        len(line_text) <= 110
                        and (avg_size >= heading_threshold or (is_bold and len(line_text.split()) <= 10))
                        and not line_text.endswith(".")
                    )
                    if looks_like_heading:
                        flush_buffer()
                        current_section = line_text
                        buffer_page = page_num
                    else:
                        if buffer_page != page_num and buffer:
                            flush_buffer()
                            buffer_page = page_num
                        buffer.append(line_text)
                flush_buffer()
                buffer_page = None

            if not blocks:
                fallback_text = _clean_whitespace(
                    "\n".join(doc[i].get_text("text") for i in range(len(doc)))
                )
                if fallback_text:
                    blocks.append(
                        DocumentBlock(
                            text=fallback_text,
                            section_path="Document",
                            page_number=1,
                            block_type="paragraph",
                        )
                    )
                else:
                    raise ParseError(f"PDF contains no extractable text: {path.name}")

            pdf_meta = doc.metadata or {}
            title = (pdf_meta.get("title") or "").strip() or path.stem.replace("_", " ").replace("-", " ")
            duration_ms = (time.perf_counter() - started) * 1000.0

            return ParsedDocument(
                doc_id=doc_id,
                source_path=str(path),
                relative_path=relative_path,
                doc_type=DocumentType.PDF,
                doc_hash=doc_hash,
                file_size_bytes=path.stat().st_size,
                title=title,
                page_count=len(doc),
                metadata={
                    "author": (pdf_meta.get("author") or "").strip(),
                    "subject": (pdf_meta.get("subject") or "").strip(),
                    "creator": (pdf_meta.get("creator") or "").strip(),
                },
                blocks=blocks,
                parse_duration_ms=round(duration_ms, 2),
            )
        finally:
            doc.close()
