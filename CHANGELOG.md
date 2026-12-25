# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-13

### Added
- SQuAD v2.0 dev loader with exact answer character spans.
- Chunkers: fixed-size word windows with overlap, sentence windows, paragraph, recursive.
- Retrievers: BM25, TF-IDF, LSA, optional sentence-transformers dense, hybrid via reciprocal rank fusion.
- Metrics: hit@k, MRR@10, hit within a context word budget, answer split rate, index time and query latency.
- CLI with `download`, `run` and `report` commands.
- Benchmark results for 36 configurations, with a summary table and charts.
- Test suite (43 tests) and GitHub Actions CI on Python 3.10 and 3.12.
