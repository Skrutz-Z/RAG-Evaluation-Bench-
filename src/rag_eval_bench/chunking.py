"""Chunking strategies.

Every chunker returns chunks as character spans over the original document, so
relevance can be judged exactly: a chunk is relevant to a query when it fully
contains one of the query's answer spans.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .data import Document

_WORD = re.compile(r"\S+")
# Split after sentence-ending punctuation followed by whitespace and an
# uppercase letter, digit or opening quote/bracket.
_SENT_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"'(\[])")
_PARA_BOUNDARY = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    start: int
    end: int
    text: str

    @property
    def n_words(self) -> int:
        return len(self.text.split())

    def contains(self, span: tuple[int, int]) -> bool:
        return self.start <= span[0] and span[1] <= self.end


def _spans(pattern: re.Pattern, text: str) -> list[tuple[int, int]]:
    """Spans of the pieces between matches of ``pattern`` (whitespace trimmed)."""
    out, pos = [], 0
    for m in pattern.finditer(text):
        out.append((pos, m.start()))
        pos = m.end()
    out.append((pos, len(text)))
    trimmed = []
    for s, e in out:
        piece = text[s:e]
        ls = len(piece) - len(piece.lstrip())
        rs = len(piece) - len(piece.rstrip())
        if e - rs > s + ls:
            trimmed.append((s + ls, e - rs))
    return trimmed


def word_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _WORD.finditer(text)]


def sentence_spans(text: str) -> list[tuple[int, int]]:
    out = []
    for ps, pe in _spans(_PARA_BOUNDARY, text):
        out.extend((ps + s, ps + e) for s, e in _spans(_SENT_BOUNDARY, text[ps:pe]))
    return out


def paragraph_spans(text: str) -> list[tuple[int, int]]:
    return _spans(_PARA_BOUNDARY, text)


def _windows(units: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    """Group consecutive units into windows of ``size`` with ``overlap`` shared units."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    if not units:
        return []
    stride = size - overlap
    out = []
    for i in range(0, len(units), stride):
        group = units[i : i + size]
        out.append((group[0][0], group[-1][1]))
        if i + size >= len(units):
            break
    return out


class Chunker:
    name: str = "base"

    def spans(self, text: str) -> list[tuple[int, int]]:
        raise NotImplementedError

    def chunk(self, doc: Document) -> list[Chunk]:
        return [
            Chunk(f"{doc.doc_id}:{i}", doc.doc_id, s, e, doc.text[s:e])
            for i, (s, e) in enumerate(self.spans(doc.text))
        ]

    def chunk_all(self, docs: list[Document]) -> list[Chunk]:
        return [c for d in docs for c in self.chunk(d)]


class FixedSizeChunker(Chunker):
    """Fixed windows of ``size`` words with ``overlap`` words shared between neighbours."""

    def __init__(self, size: int = 128, overlap: int = 32):
        _windows([(0, 0)], size, overlap)  # validate arguments early
        self.size, self.overlap = size, overlap
        self.name = f"fixed-{size}w-o{overlap}"

    def spans(self, text: str) -> list[tuple[int, int]]:
        return _windows(word_spans(text), self.size, self.overlap)


class SentenceChunker(Chunker):
    """Windows of ``n`` sentences, never crossing a paragraph boundary."""

    def __init__(self, n: int = 3, overlap: int = 1):
        _windows([(0, 0)], n, overlap)
        self.n, self.overlap = n, overlap
        self.name = f"sentence-{n}s-o{overlap}"

    def spans(self, text: str) -> list[tuple[int, int]]:
        out = []
        for ps, pe in paragraph_spans(text):
            sents = [(ps + s, ps + e) for s, e in _spans(_SENT_BOUNDARY, text[ps:pe])]
            out.extend(_windows(sents, self.n, self.overlap))
        return out


class ParagraphChunker(Chunker):
    """One chunk per paragraph: the document's own structure."""

    name = "paragraph"

    def spans(self, text: str) -> list[tuple[int, int]]:
        return paragraph_spans(text)


class RecursiveChunker(Chunker):
    """Paragraphs first; long paragraphs are packed sentence by sentence up to
    ``max_words``; a single over-long sentence falls back to word windows."""

    def __init__(self, max_words: int = 128):
        if max_words <= 0:
            raise ValueError("max_words must be > 0")
        self.max_words = max_words
        self.name = f"recursive-{max_words}w"

    def spans(self, text: str) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for ps, pe in paragraph_spans(text):
            if len(word_spans(text[ps:pe])) <= self.max_words:
                out.append((ps, pe))
                continue
            cur: tuple[int, int] | None = None
            cur_words = 0
            for s, e in _spans(_SENT_BOUNDARY, text[ps:pe]):
                s, e = ps + s, ps + e
                n = len(word_spans(text[s:e]))
                if n > self.max_words:
                    if cur:
                        out.append(cur)
                        cur, cur_words = None, 0
                    words = [(s + a, s + b) for a, b in word_spans(text[s:e])]
                    out.extend(_windows(words, self.max_words, 0))
                elif cur and cur_words + n > self.max_words:
                    out.append(cur)
                    cur, cur_words = (s, e), n
                else:
                    cur = (cur[0], e) if cur else (s, e)
                    cur_words += n
            if cur:
                out.append(cur)
        return out


def default_chunkers() -> list[Chunker]:
    return [
        FixedSizeChunker(64, 16),
        FixedSizeChunker(128, 32),
        FixedSizeChunker(256, 64),
        FixedSizeChunker(512, 128),
        SentenceChunker(3, 1),
        SentenceChunker(5, 1),
        ParagraphChunker(),
        RecursiveChunker(128),
        RecursiveChunker(256),
    ]
