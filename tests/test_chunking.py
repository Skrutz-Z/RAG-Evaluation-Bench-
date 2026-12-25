import pytest

from rag_eval_bench.chunking import (
    FixedSizeChunker,
    ParagraphChunker,
    RecursiveChunker,
    SentenceChunker,
    default_chunkers,
    sentence_spans,
)
from rag_eval_bench.data import Document

DOC = Document(
    "d0",
    "t",
    "One two three. Four five six! Seven eight nine?\n\nTen eleven. Twelve thirteen fourteen.",
)


@pytest.mark.parametrize("chunker", default_chunkers(), ids=lambda c: c.name)
def test_chunk_text_matches_span(chunker, tiny):
    docs, _ = tiny
    for doc in [DOC, *docs]:
        for c in chunker.chunk(doc):
            assert c.text == doc.text[c.start : c.end]
            assert c.text == c.text.strip() and c.text


@pytest.mark.parametrize("chunker", default_chunkers(), ids=lambda c: c.name)
def test_chunks_cover_every_word(chunker):
    covered = set()
    for c in chunker.chunk(DOC):
        covered.update(range(c.start, c.end))
    for i, ch in enumerate(DOC.text):
        if not ch.isspace():
            assert i in covered


def test_fixed_size_windows_and_overlap():
    chunks = FixedSizeChunker(size=4, overlap=1).chunk(DOC)
    assert [c.n_words for c in chunks] == [4, 4, 4, 4, 2]
    # last word of a chunk starts the next one
    assert chunks[0].text.split()[-1] == chunks[1].text.split()[0]


def test_fixed_size_rejects_bad_overlap():
    with pytest.raises(ValueError):
        FixedSizeChunker(size=4, overlap=4)


def test_sentence_split():
    sents = [DOC.text[s:e] for s, e in sentence_spans(DOC.text)]
    assert sents == [
        "One two three.",
        "Four five six!",
        "Seven eight nine?",
        "Ten eleven.",
        "Twelve thirteen fourteen.",
    ]


def test_sentence_chunker_respects_paragraphs():
    chunks = SentenceChunker(n=2, overlap=0).chunk(DOC)
    assert all("\n\n" not in c.text for c in chunks)
    assert len(chunks) == 3


def test_paragraph_chunker():
    assert [c.text[:3] for c in ParagraphChunker().chunk(DOC)] == ["One", "Ten"]


def test_recursive_packs_sentences_under_limit():
    chunks = RecursiveChunker(max_words=6).chunk(DOC)
    assert all(c.n_words <= 6 for c in chunks)
    assert chunks[0].text == "One two three. Four five six!"


def test_recursive_splits_overlong_sentence():
    doc = Document("d", "t", " ".join(f"w{i}" for i in range(10)) + ".")
    chunks = RecursiveChunker(max_words=4).chunk(doc)
    assert [c.n_words for c in chunks] == [4, 4, 2]


def test_contains():
    c = FixedSizeChunker(size=3, overlap=0).chunk(DOC)[0]
    assert c.contains((0, 3))
    assert not c.contains((0, c.end + 1))
