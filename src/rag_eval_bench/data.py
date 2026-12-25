"""Dataset loading.

The benchmark uses the SQuAD v2.0 dev set. Each Wikipedia article becomes one
document (its paragraphs joined by blank lines), and each answerable question
becomes a query whose gold evidence is the character span of its answer inside
that document. Unanswerable questions are dropped because they have no evidence
to retrieve.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

SQUAD_V2_DEV_URL = (
    "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json"
)
PARAGRAPH_SEP = "\n\n"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Query:
    qid: str
    question: str
    doc_id: str
    # Character spans (start, end) of acceptable answers in the document text.
    answer_spans: tuple[tuple[int, int], ...] = field(default_factory=tuple)


def download_squad_v2_dev(dest: str | Path) -> Path:
    """Download the SQuAD v2.0 dev set to ``dest`` unless it already exists."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(SQUAD_V2_DEV_URL, tmp)  # noqa: S310 - fixed https URL
    tmp.rename(dest)
    return dest


def parse_squad(raw: dict, max_docs: int | None = None) -> tuple[list[Document], list[Query]]:
    """Convert a SQuAD-format dict into documents and answerable queries."""
    docs: list[Document] = []
    queries: list[Query] = []
    for doc_idx, article in enumerate(raw["data"]):
        if max_docs is not None and doc_idx >= max_docs:
            break
        doc_id = f"d{doc_idx:03d}"
        parts: list[str] = []
        offset = 0
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                if qa.get("is_impossible") or not qa.get("answers"):
                    continue
                spans = sorted(
                    {
                        (offset + a["answer_start"], offset + a["answer_start"] + len(a["text"]))
                        for a in qa["answers"]
                        if context[a["answer_start"] : a["answer_start"] + len(a["text"])]
                        == a["text"]
                    }
                )
                if spans:
                    queries.append(Query(qa["id"], qa["question"], doc_id, tuple(spans)))
            parts.append(context)
            offset += len(context) + len(PARAGRAPH_SEP)
        docs.append(Document(doc_id, article["title"], PARAGRAPH_SEP.join(parts)))
    return docs, queries


def load_squad(path: str | Path, max_docs: int | None = None) -> tuple[list[Document], list[Query]]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return parse_squad(raw, max_docs=max_docs)
