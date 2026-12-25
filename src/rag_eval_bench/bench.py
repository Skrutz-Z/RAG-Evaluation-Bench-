"""Run the chunker x retriever grid and collect metrics."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable

import numpy as np

from .chunking import Chunker
from .data import Document, Query
from .metrics import hit_at_budget, hit_at_k, mrr_at_k, relevance, split_rate
from .retrievers import Retriever

DEFAULT_KS = (1, 3, 5, 10)
DEFAULT_BUDGETS = (150, 300, 600)


def evaluate(
    docs: list[Document],
    queries: list[Query],
    chunker: Chunker,
    make_retriever: Callable[[], Retriever],
    ks: Iterable[int] = DEFAULT_KS,
    budgets: Iterable[int] = DEFAULT_BUDGETS,
    depth: int = 50,
) -> dict:
    """Evaluate one (chunker, retriever) pair and return a flat metrics row."""
    ks, budgets = tuple(ks), tuple(budgets)
    chunks = chunker.chunk_all(docs)
    words = np.array([c.n_words for c in chunks])
    rel = relevance(chunks, queries)

    retriever = make_retriever()
    t0 = time.perf_counter()
    retriever.fit([c.text for c in chunks])
    t_index = time.perf_counter() - t0

    t0 = time.perf_counter()
    ranked = retriever.search([q.question for q in queries], max(depth, *ks))
    t_query = time.perf_counter() - t0

    row = {
        "chunker": chunker.name,
        "retriever": retriever.name,
        "n_chunks": len(chunks),
        "avg_chunk_words": round(float(words.mean()), 1),
        "split_rate": round(split_rate(rel), 4),
    }
    for k in ks:
        row[f"hit@{k}"] = round(hit_at_k(ranked, rel, k), 4)
    row["mrr@10"] = round(mrr_at_k(ranked, rel, 10), 4)
    for b in budgets:
        row[f"hit@{b}w"] = round(hit_at_budget(ranked, rel, words, b), 4)
    row["index_s"] = round(t_index, 2)
    row["query_ms"] = round(1000 * t_query / max(len(queries), 1), 3)
    return row


def run_grid(
    docs: list[Document],
    queries: list[Query],
    chunkers: list[Chunker],
    retriever_factories: dict[str, Callable[[], Retriever]],
    log: Callable[[str], None] = print,
    **kwargs,
) -> list[dict]:
    rows = []
    for chunker in chunkers:
        for name, factory in retriever_factories.items():
            row = evaluate(docs, queries, chunker, factory, **kwargs)
            log(
                f"{chunker.name:<18} {name:<14} hit@5={row['hit@5']:.3f} "
                f"hit@300w={row.get('hit@300w', float('nan')):.3f} mrr@10={row['mrr@10']:.3f}"
            )
            rows.append(row)
    return rows
