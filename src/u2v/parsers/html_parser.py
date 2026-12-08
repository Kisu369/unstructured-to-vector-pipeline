"""BeautifulSoup + lxml HTML parser with boilerplate removal and heading breadcrumbs."""

from __future__ import annotations

import time
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from u2v.models import DocumentBlock, DocumentType, ParsedDocument
from u2v.parsers.base import ParseError

BOILERPLATE_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "nav",
    "footer",
    "header",
    "aside",
    "form",
    "iframe",
)
CONTENT_TAGS = ("h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote", "table")


def _table_to_text(table: Tag) -> str:
    rows: list[str] = []
    for tr in table.find_all("tr"):
        cells = [" ".join(td.get_text(" ", strip=True).split()) for td in tr.find_all(["th", "td"])]
        cells = [c for c in cells if c]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


class HtmlParser:
    """Strips navigation/script boilerplate and preserves DOM section hierarchy."""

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
            raise ParseError(f"HTML file does not exist: {path}")

        try:
            raw_html = path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            raise ParseError(f"Failed to read HTML {path.name}: {exc}") from exc

        if not raw_html.strip():
            raise ParseError(f"HTML file is empty: {path.name}")

        try:
            soup = BeautifulSoup(raw_html, "lxml")
        except Exception:
            soup = BeautifulSoup(raw_html, "html.parser")

        title = ""
        if soup.title and soup.title.string:
            title = " ".join(soup.title.string.split())

        meta_desc = ""
        desc_tag = soup.find("meta", attrs={"name": "description"})
        if isinstance(desc_tag, Tag) and desc_tag.get("content"):
            meta_desc = " ".join(str(desc_tag.get("content")).split())

        for tag_name in BOILERPLATE_TAGS:
            for element in soup.find_all(tag_name):
                element.decompose()

        root = soup.find("main") or soup.find("article") or soup.body or soup
        heading_stack: list[tuple[int, str]] = []
        blocks: list[DocumentBlock] = []
        seen_texts: set[str] = set()

        for node in root.find_all(CONTENT_TAGS):
            if not isinstance(node, Tag):
                continue
            tag_name = node.name.lower()

            if tag_name in ("h1", "h2", "h3", "h4"):
                level = int(tag_name[1])
                heading_text = " ".join(node.get_text(" ", strip=True).split())
                if not heading_text:
                    continue
                if not title and level == 1:
                    title = heading_text
                heading_stack = [(lvl, txt) for lvl, txt in heading_stack if lvl < level]
                heading_stack.append((level, heading_text))
                continue

            if node.find_parent("table") is not None and tag_name != "table":
                continue

            if tag_name == "table":
                text = _table_to_text(node)
                block_type = "table"
            elif tag_name == "li":
                if node.find_parent("li") is not None:
                    continue
                text = "• " + " ".join(node.get_text(" ", strip=True).split())
                block_type = "list_item"
            else:
                text = " ".join(node.get_text(" ", strip=True).split())
                block_type = "paragraph"

            if not text or len(text) < 2 or text in seen_texts:
                continue
            seen_texts.add(text)

            section_path = " > ".join(txt for _, txt in heading_stack) if heading_stack else (title or "Body")
            blocks.append(
                DocumentBlock(
                    text=text,
                    section_path=section_path,
                    heading_level=heading_stack[-1][0] if heading_stack else 0,
                    page_number=None,
                    block_type=block_type,
                )
            )

        if not blocks:
            fallback = " ".join(root.get_text(" ", strip=True).split())
            if not fallback:
                raise ParseError(f"HTML file produced no readable content: {path.name}")
            blocks.append(
                DocumentBlock(
                    text=fallback,
                    section_path=title or "Body",
                    block_type="paragraph",
                )
            )

        duration_ms = (time.perf_counter() - started) * 1000.0
        return ParsedDocument(
            doc_id=doc_id,
            source_path=str(path),
            relative_path=relative_path,
            doc_type=DocumentType.HTML,
            doc_hash=doc_hash,
            file_size_bytes=path.stat().st_size,
            title=title or path.stem.replace("_", " ").replace("-", " "),
            page_count=None,
            metadata={"description": meta_desc},
            blocks=blocks,
            parse_duration_ms=round(duration_ms, 2),
        )
