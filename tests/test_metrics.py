import numpy as np
import pytest

from rag_eval_bench.chunking import ParagraphChunker
from rag_eval_bench.metrics import (
    hit_at_budget,
    hit_at_k,
    mrr_at_k,
    relevance,
    split_rate,
)

RANKED = np.array([[2, 0, 1], [0, 1, 2], [1, 2, 0]])
REL = [{0}, {0}, set()]


def test_hit_at_k():
    assert hit_at_k(RANKED, REL, 1) == pytest.approx(1 / 3)
    assert hit_at_k(RANKED, REL, 2) == pytest.approx(2 / 3)


def test_mrr():
    assert mrr_at_k(RANKED, REL, 10) == pytest.approx((0.5 + 1.0 + 0.0) / 3)


def test_hit_at_budget_stops_when_next_chunk_does_not_fit():
    words = np.array([50, 10, 100])
    # query 0: chunk 2 (100 words) fills a 120 budget, chunk 0 (50) does not fit -> miss
    assert hit_at_budget(RANKED[:1], REL[:1], words, 120) == 0.0
    assert hit_at_budget(RANKED[:1], REL[:1], words, 150) == 1.0
    # a first chunk larger than the budget yields no context at all
    assert hit_at_budget(RANKED[:1], REL[:1], words, 99) == 0.0


def test_relevance_and_split_rate(tiny):
    docs, queries = tiny
    chunks = ParagraphChunker().chunk_all(docs)
    rel = relevance(chunks, queries)
    assert all(len(r) == 1 for r in rel)
    assert split_rate(rel) == 0.0
    assert chunks[next(iter(rel[0]))].text.startswith("The Normans")
