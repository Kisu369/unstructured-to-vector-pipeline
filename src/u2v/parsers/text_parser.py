"""Markdown and plain-text parser preserving heading sections."""

from __future__ import annotations

import re
import time
from pathlib import Path

from u2v.models import DocumentBlock, DocumentType, ParsedDocument
from u2v.parsers.base import ParseError

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


class TextParser:
    """Parses .md and .txt files into heading-scoped DocumentBlocks."""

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
            raise ParseError(f"Text file does not exist: {path}")

        content = path.read_text(encoding="utf-8", errors="replace")
        if not content.strip():
            raise ParseError(f"Text file is empty: {path.name}")

        is_md = path.suffix.lower() == ".md"
        doc_type = DocumentType.MARKDOWN if is_md else DocumentType.TEXT
        heading_stack: list[tuple[int, str]] = []
        blocks: list[DocumentBlock] = []
        para_lines: list[str] = []
        title = ""

        def flush_para() -> None:
            nonlocal para_lines
            text = "\n".join(line.strip() for line in para_lines if line.strip()).strip()
            if text:
                section_path = (
                    " > ".join(txt for _, txt in heading_stack)
                    if heading_stack
                    else (title or "Document")
                )
                blocks.append(
                    DocumentBlock(
                        text=text,
                        section_path=section_path,
                        heading_level=heading_stack[-1][0] if heading_stack else 0,
                        block_type="paragraph",
                    )
                )
            para_lines = []

        for raw_line in content.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                flush_para()
                continue
            if is_md:
                match = HEADING_RE.match(stripped)
                if match:
                    flush_para()
                    level = len(match.group(1))
                    heading = match.group(2).strip()
                    if not title and level == 1:
                        title = heading
                    heading_stack = [(lvl, txt) for lvl, txt in heading_stack if lvl < level]
                    heading_stack.append((level, heading))
                    continue
            para_lines.append(raw_line)

        flush_para()

        if not blocks:
            raise ParseError(f"Text file has no content blocks: {path.name}")

        duration_ms = (time.perf_counter() - started) * 1000.0
        return ParsedDocument(
            doc_id=doc_id,
            source_path=str(path),
            relative_path=relative_path,
            doc_type=doc_type,
            doc_hash=doc_hash,
            file_size_bytes=path.stat().st_size,
            title=title or path.stem.replace("_", " ").replace("-", " "),
            blocks=blocks,
            parse_duration_ms=round(duration_ms, 2),
        )
