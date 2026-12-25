# rag-eval-bench

[![CI](https://github.com/Skrutz-Z/rag-eval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Skrutz-Z/rag-eval-bench/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A reproducible benchmark that measures how **chunking** and **retrieval** choices change what a RAG system actually finds, on 5,928 real questions from SQuAD v2.

![Hit@k rises with chunk size while hit under a fixed context budget collapses](assets/chunk_size_tradeoff.png)

## Why

Most RAG tutorials pick a chunk size and a retriever by habit, then report Hit@k. Hit@k has a blind spot: bigger chunks win it simply by showing the model more text. A 512-word chunk "contains the answer" more often than a 64-word one, but it also uses up the prompt.

This benchmark adds a fairer metric, **hit within a fixed context budget**. It asks: if you can give the model only 300 words of context, how often is the answer inside it?

## Results

The full grid is 9 chunkers × 4 retrievers on the SQuAD v2.0 dev set. That's 35 Wikipedia articles and 5,928 answerable questions, searched across the whole corpus. It runs in about 40 seconds on a laptop CPU.

| Finding | Evidence |
|---|---|
| Hit@k misleads when chunk sizes differ | 512-word chunks: Hit@5 = **0.953** but hit within 300 words = **0.016** |
| Small, sentence-aligned chunks win on a budget | `sentence-3s-o1` + BM25: **0.883** within 300 words, the best of 36 configurations |
| BM25 is the strongest single retriever here | Mean MRR@10: BM25 **0.832**, TF-IDF 0.806, LSA 0.673 |
| Hybrid search is not free | BM25 fused with a weaker LSA retriever drops mean MRR@10 from 0.832 to **0.749** |
| Answers are almost never cut in half | Split rate (answer not fully inside any chunk) is 0% for 8 of 9 chunkers, 0.07% for `sentence-3s-o1` |

![Chunking strategies at a 300-word budget](assets/chunkers_at_budget.png)

The top 5 configurations at a 300-word budget are below. The full table is in [`results/summary.md`](results/summary.md) and the raw numbers in [`results/results.csv`](results/results.csv).

| Chunker | Retriever | Avg words | Hit@1 | Hit@5 | MRR@10 | Hit@300w |
|---|---|---|---|---|---|---|
| `sentence-3s-o1` | `bm25` | 66 | 0.745 | 0.895 | 0.810 | **0.883** |
| `recursive-128w` | `bm25` | 89 | 0.768 | 0.916 | 0.833 | 0.874 |
| `sentence-5s-o1` | `bm25` | 94 | 0.770 | 0.917 | 0.834 | 0.873 |
| `sentence-3s-o1` | `tfidf` | 66 | 0.703 | 0.882 | 0.781 | 0.872 |
| `fixed-64w-o16` | `bm25` | 64 | 0.686 | 0.881 | 0.771 | 0.865 |

**Read this with one caveat:** SQuAD questions were written by people looking at the paragraph, so they share many words with it. That favours lexical retrievers like BM25. On paraphrased or conversational questions, neural embeddings usually close the gap. You can measure that yourself with `--retrievers bm25,dense,hybrid-dense` (see below).

## How it works

1. **Load:** each SQuAD article becomes one document, and each answerable question keeps the character span of its answer.
2. **Chunk:** every chunker returns character spans over the original text, so nothing is lost or re-tokenised.
3. **Judge relevance exactly:** a chunk is relevant when it fully contains an answer span. No LLM judge and no fuzzy matching.
4. **Retrieve:** every retriever searches all chunks from all 35 articles, in batched sparse or dense matrix products.
5. **Score:** Hit@{1,3,5,10}, MRR@10, hit within {150, 300, 600} words, split rate, index time and query latency.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the design and the trade-offs.

### Strategies compared

| Chunkers | Retrievers |
|---|---|
| `fixed-{64,128,256,512}w`, 25% overlap | `bm25`: Okapi BM25 (k1 = 1.5, b = 0.75), verified against the reference formula in tests |
| `sentence-{3,5}s-o1`: sentence windows with 1-sentence overlap | `tfidf`: sublinear TF-IDF, cosine |
| `paragraph`: the document's own paragraphs | `lsa-256`: TF-IDF + truncated SVD, a model-free dense baseline |
| `recursive-{128,256}w`: paragraphs, packed sentences, then word windows | `hybrid`: reciprocal rank fusion of BM25 + LSA |
| | `dense`, `hybrid-dense`: sentence-transformers (optional extra) |

## Quickstart

```bash
git clone https://github.com/Skrutz-Z/rag-eval-bench.git
cd rag-eval-bench
pip install -e .

python -m rag_eval_bench run          # downloads SQuAD v2 dev, runs the grid, writes results/
```

## Usage

```bash
# Quick run on 5 articles
python -m rag_eval_bench run --max-docs 5

# Your own grid
python -m rag_eval_bench run --chunkers fixed:96:24 sentence:4:1 recursive:200 \
                             --retrievers bm25,tfidf --budgets 200,400

# Neural embeddings (downloads all-MiniLM-L6-v2 from Hugging Face)
pip install -e ".[dense]"
python -m rag_eval_bench run --retrievers bm25,dense,hybrid-dense

# Rebuild the summary and charts from an existing CSV
python -m rag_eval_bench report --retriever bm25
```

You can also use it as a library:

```python
from rag_eval_bench.bench import evaluate
from rag_eval_bench.chunking import RecursiveChunker
from rag_eval_bench.data import load_squad
from rag_eval_bench.retrievers import BM25Retriever

docs, queries = load_squad("data/squad-v2-dev.json")
print(evaluate(docs, queries, RecursiveChunker(128), BM25Retriever))
```

## Project structure

```
src/rag_eval_bench/
  data.py        SQuAD loader -> documents + answer spans
  chunking.py    fixed, sentence, paragraph, recursive chunkers
  retrievers.py  BM25, TF-IDF, LSA, dense, hybrid (RRF)
  metrics.py     hit@k, MRR, hit within a word budget, split rate
  bench.py       runs the chunker x retriever grid
  report.py      summary table + charts
  cli.py         command-line interface
tests/           43 unit and end-to-end tests
results/         results.csv, summary.md, charts from the latest run
```

## Tech stack

Python 3.10+, NumPy, SciPy sparse matrices, scikit-learn, pandas, Matplotlib, pytest, Ruff and GitHub Actions. sentence-transformers is optional.

## Limitations and next steps

- Retrieval only. Generation quality (answer correctness, faithfulness) needs an LLM judge, which is the next milestone.
- One dataset. Adding a BEIR set with paraphrased queries (for example SciFact or FiQA) would test the lexical bias noted above.
- Word counts stand in for tokens. A tokenizer-based budget would match a specific model exactly.
- The sentence splitter is regex-based and can split on abbreviations, which accounts for a 0.07% split rate.
- Next ideas: cross-encoder reranking, query rewriting, and per-question-type breakdowns.

## License

[MIT](LICENSE)
