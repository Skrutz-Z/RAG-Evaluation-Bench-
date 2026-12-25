import numpy as np
import pytest

from rag_eval_bench.bench import evaluate
from rag_eval_bench.chunking import ParagraphChunker
from rag_eval_bench.retrievers import (
    BM25Retriever,
    HybridRetriever,
    LSARetriever,
    TfidfRetriever,
    build_retriever,
    tokenize,
    top_k,
)

TEXTS = [
    "The Normans were a people in France who gave their name to Normandy.",
    "Chlorophyll absorbs mostly blue and red light during photosynthesis.",
    "Norman architecture uses round arches and massive castles.",
]


def test_tokenize_drops_stopwords_and_case():
    assert tokenize("The Normans WERE in France") == ["normans", "france"]


def test_top_k_sorted():
    s = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert top_k(s, 3).tolist() == [[1, 3, 2]]
    assert top_k(s, 10).shape == (1, 4)


@pytest.mark.parametrize(
    "make",
    [BM25Retriever, TfidfRetriever, lambda: HybridRetriever([BM25Retriever(), TfidfRetriever()])],
)
def test_retrievers_find_obvious_match(make):
    r = make().fit(TEXTS)
    ranked = r.search(["what light does chlorophyll absorb", "round arches castles"], k=2)
    assert ranked.shape == (2, 2)
    assert ranked[0, 0] == 1
    assert ranked[1, 0] == 2


def test_lsa_returns_valid_ranking():
    r = LSARetriever(dims=2).fit(TEXTS)
    ranked = r.search(["what light does chlorophyll absorb"], k=3)
    assert sorted(ranked[0].tolist()) == [0, 1, 2]
    assert ranked[0, 0] == 1


def test_bm25_matches_reference_formula():
    texts = ["apple apple banana", "banana cherry", "cherry cherry cherry date"]
    r = BM25Retriever(k1=1.2, b=0.75).fit(texts)
    got = r.scores(["apple cherry"])[0]
    docs = [t.split() for t in texts]
    avgdl = np.mean([len(d) for d in docs])
    n = len(docs)

    def score(doc):
        total = 0.0
        for term in ["apple", "cherry"]:
            df = sum(term in d for d in docs)
            idf = np.log((n - df + 0.5) / (df + 0.5) + 1)
            tf = doc.count(term)
            total += idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * len(doc) / avgdl))
        return total

    assert got == pytest.approx([score(d) for d in docs], rel=1e-5)


def test_build_retriever_names():
    assert build_retriever("bm25").name == "bm25"
    assert build_retriever("lsa-64").name == "lsa-64"
    assert build_retriever("hybrid").name.startswith("hybrid(")
    with pytest.raises(ValueError):
        build_retriever("nope")


def test_evaluate_end_to_end(tiny):
    docs, queries = tiny
    row = evaluate(docs, queries, ParagraphChunker(), BM25Retriever, budgets=(20, 300))
    assert row["n_chunks"] == 3
    assert row["hit@10"] == 1.0
    assert 0 <= row["hit@1"] <= row["hit@3"] <= row["hit@10"]
    assert row["hit@20w"] <= row["hit@300w"]
