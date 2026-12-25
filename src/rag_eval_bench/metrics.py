"""Retrieval metrics.

A chunk is *relevant* to a query when it fully contains one of the query's
answer spans. Queries whose answer is cut across chunk boundaries have no
relevant chunk and count as misses: that cost belongs to the chunking strategy.

Metrics
- hit@k: share of queries with a relevant chunk in the top k.
- mrr@10: mean reciprocal rank of the first relevant chunk (0 beyond rank 10).
- hit@budget: share of queries with a relevant chunk inside the first W words
  of context, filling the prompt with ranked chunks until the next one would
  not fit. This compares chunk sizes fairly: bigger chunks raise hit@k simply
  by showing the model more text.
- split_rate: share of queries for which no chunk contains the answer at all.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .chunking import Chunk
from .data import Query


def relevance(chunks: list[Chunk], queries: list[Query]) -> list[set[int]]:
    """For each query, the indices of chunks that fully contain an answer span."""
    by_doc: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(chunks):
        by_doc[c.doc_id].append(i)
    out = []
    for q in queries:
        out.append(
            {i for i in by_doc[q.doc_id] if any(chunks[i].contains(s) for s in q.answer_spans)}
        )
    return out


def hit_at_k(ranked: np.ndarray, rel: list[set[int]], k: int) -> float:
    return float(
        np.mean([bool(r & set(row[:k].tolist())) for row, r in zip(ranked, rel, strict=False)])
    )


def mrr_at_k(ranked: np.ndarray, rel: list[set[int]], k: int = 10) -> float:
    total = 0.0
    for row, r in zip(ranked, rel, strict=False):
        for rank, idx in enumerate(row[:k].tolist(), start=1):
            if idx in r:
                total += 1.0 / rank
                break
    return total / max(len(rel), 1)


def hit_at_budget(
    ranked: np.ndarray, rel: list[set[int]], chunk_words: np.ndarray, budget: int
) -> float:
    hits = 0
    for row, r in zip(ranked, rel, strict=False):
        used = 0
        for idx in row.tolist():
            used += int(chunk_words[idx])
            if used > budget:
                break
            if idx in r:
                hits += 1
                break
    return hits / max(len(rel), 1)


def split_rate(rel: list[set[int]]) -> float:
    return float(np.mean([not r for r in rel])) if rel else 0.0
