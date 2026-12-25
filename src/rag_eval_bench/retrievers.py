"""Retrievers.

All retrievers share one interface: ``fit(texts)`` indexes the chunk texts and
``search(queries, k)`` returns a ``(n_queries, k)`` array of chunk indices,
best first. Searching is batched so the full SQuAD dev set runs in seconds.
"""

from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` highest scores per row, sorted best first."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


class Retriever:
    name = "base"
    batch_size = 512

    def fit(self, texts: list[str]) -> Retriever:
        raise NotImplementedError

    def scores(self, queries: list[str]) -> np.ndarray:
        """Dense ``(n_queries, n_chunks)`` score matrix for one batch."""
        raise NotImplementedError

    def search(self, queries: list[str], k: int) -> np.ndarray:
        out = [
            top_k(self.scores(queries[i : i + self.batch_size]), k)
            for i in range(0, len(queries), self.batch_size)
        ]
        return np.vstack(out) if out else np.zeros((0, k), dtype=int)


class BM25Retriever(Retriever):
    """Okapi BM25 computed as one sparse matrix product per batch."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.name = "bm25"

    def fit(self, texts):
        self.vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        tf = self.vec.fit_transform(texts).tocsr().astype(np.float32)
        n = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log((n - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * dl / max(dl.mean(), 1e-9))
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        data = tf.data * (self.k1 + 1) / (tf.data + norm[rows]) * idf[tf.indices]
        self.weights = sparse.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape).T.tocsr()
        return self

    def scores(self, queries):
        q = self.vec.transform(queries)
        q.data[:] = 1.0  # each query term counts once
        return (q @ self.weights).toarray()


class TfidfRetriever(Retriever):
    def __init__(self):
        self.name = "tfidf"

    def fit(self, texts):
        self.vec = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True
        )
        self.matrix = self.vec.fit_transform(texts).T.tocsr()
        return self

    def scores(self, queries):
        return (self.vec.transform(queries) @ self.matrix).toarray()


class LSARetriever(Retriever):
    """Latent semantic analysis: TF-IDF projected to ``dims`` dense dimensions.
    A cheap dense baseline that needs no model download."""

    def __init__(self, dims: int = 256, seed: int = 0):
        self.dims, self.seed = dims, seed
        self.name = f"lsa-{dims}"

    def fit(self, texts):
        self.vec = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True
        )
        x = self.vec.fit_transform(texts)
        dims = max(1, min(self.dims, x.shape[0] - 1, x.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=dims, random_state=self.seed)
        self.emb = normalize(self.svd.fit_transform(x)).astype(np.float32)
        return self

    def scores(self, queries):
        q = normalize(self.svd.transform(self.vec.transform(queries))).astype(np.float32)
        return q @ self.emb.T


class DenseRetriever(Retriever):
    """Neural embeddings via sentence-transformers (``pip install .[dense]``)."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model
        self.name = "dense-" + model.rsplit("/", 1)[-1]

    def _encode(self, texts):
        return self.model.encode(
            texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)

    def fit(self, texts):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Dense retrieval needs: pip install '.[dense]'") from e
        self.model = SentenceTransformer(self.model_name)
        self.emb = self._encode(texts)
        return self

    def scores(self, queries):
        return self._encode(queries) @ self.emb.T


class HybridRetriever(Retriever):
    """Reciprocal rank fusion (Cormack et al., 2009) of several retrievers."""

    def __init__(self, retrievers: list[Retriever], k_rrf: int = 60, depth: int = 100):
        self.retrievers, self.k_rrf, self.depth = retrievers, k_rrf, depth
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def fit(self, texts):
        self.n = len(texts)
        for r in self.retrievers:
            r.fit(texts)
        return self

    def scores(self, queries):
        fused = np.zeros((len(queries), self.n), dtype=np.float32)
        rows = np.arange(len(queries))[:, None]
        for r in self.retrievers:
            ranked = top_k(r.scores(queries), self.depth)
            fused[rows, ranked] += 1.0 / (self.k_rrf + 1 + np.arange(ranked.shape[1]))
        return fused


def build_retriever(name: str) -> Retriever:
    """Build a retriever from a CLI name: bm25, tfidf, lsa, dense, hybrid, hybrid-dense."""
    name = name.strip().lower()
    if name == "bm25":
        return BM25Retriever()
    if name == "tfidf":
        return TfidfRetriever()
    if name.startswith("lsa"):
        return LSARetriever(int(name.split("-")[1]) if "-" in name else 256)
    if name == "dense":
        return DenseRetriever()
    if name == "hybrid":
        return HybridRetriever([BM25Retriever(), LSARetriever()])
    if name == "hybrid-dense":
        return HybridRetriever([BM25Retriever(), DenseRetriever()])
    raise ValueError(f"unknown retriever: {name}")
