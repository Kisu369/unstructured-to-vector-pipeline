"""Base parser interfaces, error types, and extension dispatch registry."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from u2v.models import ParsedDocument


class ParseError(Exception):
    """Raised when a document cannot be parsed cleanly."""


class DocumentParser(Protocol):
    """Protocol implemented by format-specific document parsers."""

    def parse(
        self,
        path: Path,
        *,
        doc_id: str,
        relative_path: str,
        doc_hash: str,
    ) -> ParsedDocument:
        """Extract normalized structural blocks and metadata from a source file."""


class ParserRegistry:
    """Extension-based parser registry."""

    def __init__(self) -> None:
        self._parsers: dict[str, DocumentParser] = {}

    def register(self, extensions: tuple[str, ...], parser: DocumentParser) -> None:
        for ext in extensions:
            self._parsers[ext.lower()] = parser

    def get(self, path: Path) -> DocumentParser:
        ext = path.suffix.lower()
        parser = self._parsers.get(ext)
        if parser is None:
            raise ParseError(f"Unsupported file extension: {ext!r} for {path.name}")
        return parser

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in self._parsers


def build_default_registry() -> ParserRegistry:
    """Construct the default registry covering PDF, HTML, Markdown, and text."""
    from u2v.parsers.html_parser import HtmlParser
    from u2v.parsers.pdf_parser import PdfParser
    from u2v.parsers.text_parser import TextParser

    registry = ParserRegistry()
    registry.register((".pdf",), PdfParser())
    registry.register((".html", ".htm"), HtmlParser())
    registry.register((".md", ".txt"), TextParser())
    return registry


def parse_document_file(
    path: Path,
    *,
    doc_id: str,
    relative_path: str,
    doc_hash: str,
) -> ParsedDocument:
    """Convenience function to parse a single document with the default registry."""
    registry = build_default_registry()
    parser = registry.get(path)
    return parser.parse(
        path,
        doc_id=doc_id,
        relative_path=relative_path,
        doc_hash=doc_hash,
    )
