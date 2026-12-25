# Architecture

## Data flow

```
SQuAD v2 JSON ──► data.load_squad ──► Documents + Queries (answer char spans)
                                         │
                       Chunker.chunk_all │  (character spans over the original text)
                                         ▼
                                      Chunks ──► metrics.relevance ──► relevant chunk ids per query
                                         │
                         Retriever.fit   │
                                         ▼
               questions ──► Retriever.search ──► ranked chunk ids (n_queries × depth)
                                         │
                                         ▼
                 metrics: hit@k · MRR@10 · hit within W words · split rate
                                         │
                                         ▼
                 bench.run_grid ──► results.csv ──► report: summary.md + charts
```

## Components

| Module | Responsibility |
|---|---|
| `data.py` | Downloads SQuAD v2 dev, joins each article's paragraphs into one document, and maps every answer to a character span in that document. Unanswerable questions are dropped. |
| `chunking.py` | Chunkers return `(start, end)` spans, so a chunk's text is always an exact slice of the document. |
| `retrievers.py` | `fit(texts)` and `search(queries, k)`. Scoring is batched as matrix products: sparse for BM25 and TF-IDF, dense for LSA and neural embeddings. |
| `metrics.py` | Pure functions over the ranked index array and per-query relevant sets. |
| `bench.py` | Runs one `(chunker, retriever)` pair per call and returns a flat row, with timings. |
| `report.py` | Builds the markdown table and the two charts from the CSV. |
| `cli.py` | `download`, `run`, `report`. |

## Design decisions

**Exact, span-based relevance instead of an LLM judge.** A chunk counts as relevant only if it fully contains a human-labelled answer span. Results are deterministic, free to compute and reproducible in CI. The cost is that a chunk paraphrasing the answer, without the exact span, counts as a miss. SQuAD answers are extractive, so this is rare.

**Retrieval over the whole corpus, not per article.** Each question searches all chunks from all 35 articles. That's closer to a real RAG index and makes the task harder than SQuAD's original paragraph-given setting.

**Context budget as the headline metric.** Hit@k rewards larger chunks for showing more text. `hit@W words` fills a prompt with ranked chunks until the next one would not fit, then checks for the answer. A chunk larger than the budget therefore contributes nothing, which matches what happens in a real prompt.

**Own BM25 implementation.** BM25 is a single sparse matrix product per query batch, so the full grid runs in about 40 s on a CPU. Common pure-Python BM25 libraries score one query at a time. A test checks the scores against the reference formula.

**LSA as the default "dense" baseline.** Neural embedding models need a download and ideally a GPU. LSA gives a dense, model-free comparison that runs anywhere, including CI. Real embeddings are one flag away (`--retrievers dense`).

**Reciprocal rank fusion for hybrid search.** RRF (k = 60) fuses ranks rather than raw scores, so retrievers with different score scales combine without calibration. The results show fusion only helps when both inputs are strong.

## Trade-offs and known limits

- Words stand in for tokens in the budget, roughly 1.3 tokens per word for English.
- The regex sentence splitter can break on abbreviations such as "U.S. Army".
- Dense retrieval stores the full score matrix per batch (512 × n_chunks). That's fine for thousands of chunks; millions would need an ANN index such as FAISS.
