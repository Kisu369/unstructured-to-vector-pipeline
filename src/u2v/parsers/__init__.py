"""Document parsers package for PDF, HTML, Markdown, and plain text."""

from u2v.parsers.base import ParseError, ParserRegistry, parse_document_file
from u2v.parsers.pool import ParseOutcome, parse_files_parallel

__all__ = [
    "ParseError",
    "ParseOutcome",
    "ParserRegistry",
    "parse_document_file",
    "parse_files_parallel",
]
