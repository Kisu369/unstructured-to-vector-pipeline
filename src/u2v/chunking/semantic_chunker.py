"""Structure-aware semantic chunker using lexical cohesion / embedding similarity."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from u2v.hashing import make_chunk_id, sha256_text
from u2v.models import DocumentBlock, ParsedDocument, SemanticChunk, utc_now_iso

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bProf)(?<!\be\.g)(?<!\bi\.e)(?<!\bv\d)"
    r"(?<=[.!?])\s+(?=[A-Z0-9\[•\"'(])"
)
_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "with",
        "within",
    }
)


def estimate_tokens(text: str) -> int:
    """Fast token estimate (~0.75 words/token or chars/4)."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text.split()) * 1.3)))


def split_sentences(text: str) -> list[str]:
    """Split paragraph text into coherent sentences while preserving bullets/newlines."""
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = _SENTENCE_SPLIT_RE.split(line)
        for p in parts:
            cleaned = p.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def _tokenize_content(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS]


def _tfidf_similarity_pairs(pairs: list[tuple[str, str]]) -> list[float]:
    """Compute TF-IDF cosine similarity for each (left_window, right_window) boundary pair."""
    if not pairs:
        return []

    all_texts: list[str] = []
    for left, right in pairs:
        all_texts.append(left)
        all_texts.append(right)

    tokenized = [_tokenize_content(t) for t in all_texts]
    doc_freq: Counter[str] = Counter()
    for tokens in tokenized:
        doc_freq.update(set(tokens))

    n_docs = len(all_texts)
    vocab = {term: idx for idx, term in enumerate(doc_freq.keys())}
    if not vocab:
        return [1.0] * len(pairs)

    matrix = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    for row_idx, tokens in enumerate(tokenized):
        counts = Counter(tokens)
        total = max(1, len(tokens))
        for term, cnt in counts.items():
            idf = math.log((1.0 + n_docs) / (1.0 + doc_freq[term])) + 1.0
            matrix[row_idx, vocab[term]] = (cnt / total) * idf

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    matrix = matrix / norms

    sims: list[float] = []
    for pair_idx in range(len(pairs)):
        left_vec = matrix[2 * pair_idx]
        right_vec = matrix[2 * pair_idx + 1]
        sim = float(np.dot(left_vec, right_vec))
        sims.append(max(0.0, min(1.0, sim)))
    return sims


@dataclass(slots=True)
class _SentenceUnit:
    text: str
    page_number: int | None
    tokens: int


class SemanticChunker:
    """Splits ParsedDocument into semantically cohesive, metadata-rich chunks.

    Algorithm:
    1. Groups blocks by `section_path` so headings never bleed across boundaries.
    2. Splits sections into sentence units and builds 2-sentence context windows.
    3. Measures adjacent semantic similarity (via custom embedder or local TF-IDF).
    4. Breaks chunks at local similarity valleys once `min_tokens` is satisfied,
       and hard-caps at `max_tokens` with `overlap_sentences` sentence carry-over.
    """

    def __init__(
        self,
        *,
        min_tokens: int = 60,
        max_tokens: int = 380,
        overlap_sentences: int = 1,
        semantic_threshold: float = 0.22,
        prefix_section_breadcrumbs: bool = True,
        similarity_embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
    ) -> None:
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.overlap_sentences = overlap_sentences
        self.semantic_threshold = semantic_threshold
        self.prefix_section_breadcrumbs = prefix_section_breadcrumbs
        self.similarity_embedder = similarity_embedder

    def _adjacent_similarities(self, units: list[_SentenceUnit]) -> list[float]:
        if len(units) < 2:
            return []

        # Non-overlapping boundary windows: [idx-1..idx] vs [idx+1..idx+2]
        pairs: list[tuple[str, str]] = []
        for idx in range(len(units) - 1):
            left_start = max(0, idx - 1)
            right_end = min(len(units), idx + 3)
            left_txt = " ".join(u.text for u in units[left_start : idx + 1])
            right_txt = " ".join(u.text for u in units[idx + 1 : right_end])
            pairs.append((left_txt, right_txt))

        if self.similarity_embedder is not None:
            left_vecs = self.similarity_embedder([p[0] for p in pairs])
            right_vecs = self.similarity_embedder([p[1] for p in pairs])
            l_norms = np.where(
                np.linalg.norm(left_vecs, axis=1, keepdims=True) == 0.0,
                1.0,
                np.linalg.norm(left_vecs, axis=1, keepdims=True),
            )
            r_norms = np.where(
                np.linalg.norm(right_vecs, axis=1, keepdims=True) == 0.0,
                1.0,
                np.linalg.norm(right_vecs, axis=1, keepdims=True),
            )
            l_normed = left_vecs / l_norms
            r_normed = right_vecs / r_norms
            return [
                float(max(0.0, min(1.0, np.dot(l_normed[i], r_normed[i]))))
                for i in range(len(pairs))
            ]
        return _tfidf_similarity_pairs(pairs)

    def _group_blocks_by_section(
        self, blocks: list[DocumentBlock]
    ) -> list[tuple[str, list[DocumentBlock]]]:
        grouped: list[tuple[str, list[DocumentBlock]]] = []
        for blk in blocks:
            if not blk.text.strip():
                continue
            if grouped and grouped[-1][0] == blk.section_path:
                grouped[-1][1].append(blk)
            else:
                grouped.append((blk.section_path, [blk]))
        return grouped

    def _split_long_sentence(self, sentence: str) -> list[str]:
        words = sentence.split()
        max_words = max(20, int(self.max_tokens / 1.3))
        if len(words) <= max_words:
            return [sentence]
        slices: list[str] = []
        for i in range(0, len(words), max_words):
            slices.append(" ".join(words[i : i + max_words]))
        return slices

    def _chunk_section(
        self, section_path: str, blocks: list[DocumentBlock]
    ) -> list[tuple[str, list[int]]]:
        units: list[_SentenceUnit] = []
        for blk in blocks:
            for sent in split_sentences(blk.text):
                for piece in self._split_long_sentence(sent):
                    units.append(
                        _SentenceUnit(
                            text=piece,
                            page_number=blk.page_number,
                            tokens=estimate_tokens(piece),
                        )
                    )

        if not units:
            return []

        sims = self._adjacent_similarities(units)
        dynamic_cutoff = self.semantic_threshold
        if sims:
            p20 = float(np.percentile(sims, 20))
            dynamic_cutoff = max(self.semantic_threshold, min(0.55, p20))

        chunks: list[tuple[str, list[int]]] = []
        current: list[_SentenceUnit] = []
        current_tokens = 0

        def emit_current() -> None:
            if not current:
                return
            body = " ".join(u.text for u in current).strip()
            pages = sorted({u.page_number for u in current if u.page_number is not None})
            chunks.append((body, pages))

        for idx, unit in enumerate(units):
            if current and current_tokens + unit.tokens > self.max_tokens:
                emit_current()
                carry = (
                    current[-self.overlap_sentences :]
                    if self.overlap_sentences > 0
                    else []
                )
                current = list(carry)
                current_tokens = sum(u.tokens for u in current)

            current.append(unit)
            current_tokens += unit.tokens

            if idx < len(sims) and current_tokens >= self.min_tokens:
                if sims[idx] < dynamic_cutoff:
                    emit_current()
                    carry = (
                        current[-self.overlap_sentences :]
                        if self.overlap_sentences > 0
                        else []
                    )
                    current = list(carry)
                    current_tokens = sum(u.tokens for u in current)

        emit_current()
        return chunks

    def chunk_document(
        self,
        document: ParsedDocument,
        *,
        redacted_entity_types: list[str] | None = None,
        total_doc_redactions: int = 0,
    ) -> list[SemanticChunk]:
        """Produce deterministic, metadata-rich SemanticChunk objects for a document."""
        grouped = self._group_blocks_by_section(document.blocks)
        results: list[SemanticChunk] = []
        chunk_index = 0
        now = utc_now_iso()

        for section_path, sec_blocks in grouped:
            raw_chunks = self._chunk_section(section_path, sec_blocks)
            for body, pages in raw_chunks:
                if self.prefix_section_breadcrumbs and section_path:
                    text = f"[Document: {document.title} | Section: {section_path}]\n{body}"
                else:
                    text = body

                chunk_pii_count = text.count("[REDACTED_")
                if chunk_pii_count == 0 and total_doc_redactions > 0:
                    # Handle pseudonymized markers like [EMAIL_a1b2c3]
                    chunk_pii_count = len(re.findall(r"\[[A-Z_]+_[0-9a-f]{6}\]", text))

                chunk_hash = sha256_text(text)
                chunk_id = make_chunk_id(document.doc_id, chunk_index, chunk_hash)
                results.append(
                    SemanticChunk(
                        chunk_id=chunk_id,
                        doc_id=document.doc_id,
                        source_path=document.source_path,
                        relative_path=document.relative_path,
                        doc_type=document.doc_type,
                        doc_hash=document.doc_hash,
                        chunk_hash=chunk_hash,
                        chunk_index=chunk_index,
                        text=text,
                        section_path=section_path,
                        page_numbers=pages,
                        token_estimate=estimate_tokens(text),
                        pii_redacted_count=chunk_pii_count,
                        pii_entities=list(redacted_entity_types or []),
                        title=document.title,
                        ingested_at=now,
                    )
                )
                chunk_index += 1

        return results
