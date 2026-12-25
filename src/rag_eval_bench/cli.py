"""Command-line interface: ``rag-eval-bench {download,run,report}``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .chunking import (
    FixedSizeChunker,
    ParagraphChunker,
    RecursiveChunker,
    SentenceChunker,
    default_chunkers,
)
from .data import download_squad_v2_dev, load_squad
from .retrievers import build_retriever

DEFAULT_DATA = Path("data/squad-v2-dev.json")


def parse_chunker(spec: str):
    """fixed:128:32 | sentence:3:1 | paragraph | recursive:256"""
    kind, *args = spec.split(":")
    nums = [int(a) for a in args]
    if kind == "fixed":
        return FixedSizeChunker(*nums)
    if kind == "sentence":
        return SentenceChunker(*nums)
    if kind == "paragraph":
        return ParagraphChunker()
    if kind == "recursive":
        return RecursiveChunker(*nums)
    raise argparse.ArgumentTypeError(f"unknown chunker spec: {spec}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="rag-eval-bench",
        description="Benchmark chunking and retrieval strategies for RAG on SQuAD v2.",
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download the SQuAD v2.0 dev set")
    d.add_argument("--data", type=Path, default=DEFAULT_DATA)

    r = sub.add_parser("run", help="run the chunker x retriever grid")
    r.add_argument("--data", type=Path, default=DEFAULT_DATA)
    r.add_argument("--max-docs", type=int, default=None, help="limit articles (quick runs)")
    r.add_argument(
        "--chunkers",
        nargs="+",
        type=parse_chunker,
        default=None,
        help="e.g. fixed:128:32 sentence:3:1 paragraph recursive:256 (default: 9 presets)",
    )
    r.add_argument(
        "--retrievers",
        default="bm25,tfidf,lsa,hybrid",
        help="comma list of bm25,tfidf,lsa[-DIMS],dense,hybrid,hybrid-dense",
    )
    r.add_argument("--budgets", default="150,300,600", help="context budgets in words")
    r.add_argument("--out", type=Path, default=Path("results"))

    rep = sub.add_parser("report", help="build summary.md and charts from results.csv")
    rep.add_argument("--results", type=Path, default=Path("results/results.csv"))
    rep.add_argument("--out", type=Path, default=Path("results"))
    rep.add_argument("--retriever", default=None, help="retriever to chart (default: best)")

    a = p.parse_args(argv)

    if a.cmd == "download":
        print(download_squad_v2_dev(a.data))
        return 0

    if a.cmd == "run":
        import pandas as pd

        from .bench import run_grid
        from .report import write_report

        download_squad_v2_dev(a.data)
        docs, queries = load_squad(a.data, max_docs=a.max_docs)
        print(f"{len(docs)} documents, {len(queries)} answerable questions", file=sys.stderr)
        names = [n for n in a.retrievers.split(",") if n]
        factories = {n: (lambda n=n: build_retriever(n)) for n in names}
        budgets = tuple(int(b) for b in a.budgets.split(","))
        rows = run_grid(docs, queries, a.chunkers or default_chunkers(), factories, budgets=budgets)
        a.out.mkdir(parents=True, exist_ok=True)
        csv = a.out / "results.csv"
        pd.DataFrame(rows).to_csv(csv, index=False)
        if 300 in budgets:
            write_report(csv, a.out)
        print(f"wrote {csv}", file=sys.stderr)
        return 0

    if a.cmd == "report":
        from .report import write_report

        for path in write_report(a.results, a.out, a.retriever).values():
            print(path)
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
