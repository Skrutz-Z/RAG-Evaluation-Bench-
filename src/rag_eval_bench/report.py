"""Turn a results CSV into a markdown summary and two charts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Reference categorical palette (light mode), slots in fixed order.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def markdown_summary(df: pd.DataFrame, budget_col: str = "hit@300w") -> str:
    cols = [
        "chunker",
        "retriever",
        "avg_chunk_words",
        "split_rate",
        "hit@1",
        "hit@5",
        "mrr@10",
        budget_col,
    ]
    table = df.sort_values(budget_col, ascending=False)[cols]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in table.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in ("chunker", "retriever"):
                cells.append(f"`{v}`")
            elif c == "avg_chunk_words":
                cells.append(f"{v:.0f}")
            else:
                cells.append(f"{v:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_size_tradeoff(
    df: pd.DataFrame, retriever: str, out: Path, budget_col: str = "hit@300w"
) -> None:
    """hit@5 keeps rising with chunk size; hit under a fixed word budget does not."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df[(df.retriever == retriever) & df.chunker.str.startswith("fixed-")].copy()
    d["size"] = d.chunker.str.extract(r"fixed-(\d+)w").astype(int)
    d = d.sort_values("size")
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    _style(ax)
    ax.grid(axis="x", visible=False)
    for col, color, label in (
        (("hit@5"), BLUE, "Hit@5 (top 5 chunks, any size)"),
        (budget_col, ORANGE, f"Hit within {budget_col[4:-1]} words"),
    ):
        ax.plot(
            d["size"],
            d[col],
            color=color,
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=2,
            zorder=3,
        )
        last = d.iloc[-1]
        ax.annotate(
            label,
            (last["size"], last[col]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
        for _, r in d.iterrows():
            ax.annotate(
                f"{r[col]:.2f}",
                (r["size"], r[col]),
                xytext=(0, 9) if color == BLUE else (-7, 5),  # blue above, orange up-left
                textcoords="offset points",
                ha="center" if color == BLUE else "right",
                fontsize=8,
                color=TEXT_2,
            )
    ax.set_xscale("log", base=2)
    ax.set_xticks(d["size"].tolist(), [f"{s}" for s in d["size"]])
    ax.set_xlabel("Chunk size (words, fixed windows, 25% overlap)", color=TEXT_2, fontsize=9)
    ax.set_ylabel("Share of questions with the answer retrieved", color=TEXT_2, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title(
        f"Bigger chunks inflate Hit@k; a fixed context budget shows the real cost\n"
        f"({retriever}, SQuAD v2 dev)",
        loc="left",
        fontsize=10.5,
        color=TEXT,
    )
    fig.subplots_adjust(right=0.68)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_chunkers(
    df: pd.DataFrame, retriever: str, out: Path, budget_col: str = "hit@300w"
) -> None:
    """One bar per chunker for the chosen retriever, sorted best first."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df[df.retriever == retriever].sort_values(budget_col)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    _style(ax)
    ax.grid(axis="y", visible=False)
    bars = ax.barh(d["chunker"], d[budget_col], color=BLUE, height=0.62)
    for b, v in zip(bars, d[budget_col], strict=False):
        ax.text(
            v + 0.01,
            b.get_y() + b.get_height() / 2,
            f"{v:.3f}",
            va="center",
            fontsize=8.5,
            color=TEXT,
        )
    ax.set_xlim(0, 1)
    ax.tick_params(axis="y", labelcolor=TEXT)
    ax.set_xlabel(f"Hit within {budget_col[4:-1]} words of context", color=TEXT_2, fontsize=9)
    ax.set_title(
        f"Chunking strategies at a fixed context budget ({retriever})",
        loc="left",
        fontsize=10.5,
        color=TEXT,
    )
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(
    csv_path: str | Path,
    out_dir: str | Path,
    retriever: str | None = None,
    budget_col: str = "hit@300w",
) -> dict[str, Path]:
    df = pd.read_csv(csv_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if retriever is None:  # chart the retriever with the best average budget score
        retriever = df.groupby("retriever")[budget_col].mean().idxmax()
    paths = {
        "summary": out_dir / "summary.md",
        "tradeoff": out_dir / "chunk_size_tradeoff.png",
        "chunkers": out_dir / "chunkers_at_budget.png",
    }
    paths["summary"].write_text(markdown_summary(df, budget_col), encoding="utf-8")
    plot_size_tradeoff(df, retriever, paths["tradeoff"], budget_col)
    plot_chunkers(df, retriever, paths["chunkers"], budget_col)
    return paths
