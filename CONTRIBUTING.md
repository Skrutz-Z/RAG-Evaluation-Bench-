# Contributing

Thanks for your interest. Bug reports, new chunkers, new retrievers and new datasets are all welcome.

## Setup

```bash
git clone https://github.com/Skrutz-Z/rag-eval-bench.git
cd rag-eval-bench
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Before opening a pull request

```bash
ruff check .
ruff format .
pytest -q
```

CI runs the same three checks, plus a 3-article smoke run of the benchmark.

## Adding a chunker or retriever

- **Chunker:** subclass `Chunker` in `chunking.py`, implement `spans(text)` returning `(start, end)` character spans, and give it a descriptive `name`. The shared tests in `tests/test_chunking.py` check every chunker in `default_chunkers()` for exact spans and full coverage.
- **Retriever:** subclass `Retriever` in `retrievers.py` and implement `fit(texts)` and `scores(queries)`, which returns a dense `(n_queries, n_chunks)` array. Register a CLI name in `build_retriever`.
- Add a test, and if the change affects results, re-run `python -m rag_eval_bench run` and commit the updated `results/`.

## Commit messages

Use the imperative mood and keep the summary short, for example "Add cross-encoder reranker".
