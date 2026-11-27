"""Figures for the audit report. Every figure is drawn from the audited manifest only."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SERIES_1 = "#257de0"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def class_distribution(counts: pd.Series, title: str, out: Path, top: int = 40) -> Path:
    """Horizontal bars, sorted, count labelled on each bar end (single series, no legend)."""
    counts = counts.sort_values(ascending=True)
    hidden = 0
    if len(counts) > top:
        hidden = len(counts) - top
        counts = counts.iloc[-top:]
    h = max(2.2, 0.24 * len(counts) + 1.0)
    fig, ax = plt.subplots(figsize=(8, h), dpi=150)
    ax.barh(counts.index.astype(str), counts.values, color=SERIES_1, height=0.7)
    for y, v in enumerate(counts.values):
        ax.text(v, y, f" {v:,}", va="center", ha="left", fontsize=7, color=TEXT_PRIMARY)
    _style(ax)
    ax.set_xlabel("images", color=TEXT_SECONDARY, fontsize=8)
    sub = f" (largest {top} of {top + hidden} classes)" if hidden else ""
    ax.set_title(title + sub, loc="left", fontsize=10, color=TEXT_PRIMARY)
    ax.set_xlim(0, counts.max() * 1.15)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def duplicate_examples(pairs: list[tuple[str, str, str]], out: Path, thumb: int = 160) -> Path | None:
    """Side-by-side thumbnails of near-duplicate pairs so a human can judge them."""
    from PIL import Image

    if not pairs:
        return None
    n = len(pairs)
    fig, axes = plt.subplots(n, 2, figsize=(4.2, 2.1 * n), dpi=110)
    if n == 1:
        axes = [axes]
    for (a, b, caption), (ax1, ax2) in zip(pairs, axes):
        for ax, p in ((ax1, a), (ax2, b)):
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((thumb, thumb))
                ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(Path(p).name[:28], fontsize=6, color=TEXT_SECONDARY)
        ax1.set_title(caption, fontsize=7, loc="left", color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def contact_sheet(paths: list[str], captions: list[str], out: Path, cols: int = 6, thumb: int = 200) -> Path:
    from PIL import Image

    rows = -(-len(paths) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.3), dpi=100)
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]
    for ax in axes:
        ax.axis("off")
    for ax, p, c in zip(axes, paths, captions):
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((thumb, thumb))
            ax.imshow(im)
        ax.set_title(str(c)[:22], fontsize=6, color=TEXT_SECONDARY)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
