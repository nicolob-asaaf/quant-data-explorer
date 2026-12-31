"""Static charts for reports and notebooks: missingno for missing data, seaborn for the rest."""

from __future__ import annotations

import io
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .plots import BLUE, measure_columns

RGB = tuple(int(BLUE[i:i + 2], 16) / 255 for i in (1, 3, 5))
MISSINGNO_VIEWS = {
    "Matrix": "Each row of the file is a line and white means missing. The right-hand curve counts filled cells per row.",
    "Bar": "How many values each column holds.",
    "Heatmap": "Do two columns go missing together? 1 means always together, -1 means one or the other.",
    "Dendrogram": "Groups columns by how alike their gaps are. Columns that join near zero go missing together.",
}


def missing_figure(df: pd.DataFrame, view: str = "Matrix", max_rows: int = 5_000, max_columns: int = 40) -> tuple[Figure | None, str]:
    """A missingno chart and a note on what was left out. The figure is None when it would be empty."""
    if view not in MISSINGNO_VIEWS:
        raise ValueError(f"Unknown view: {view}")
    share = df.isna().mean()
    if df.empty or not share.gt(0).any():
        return None, "No cells are marked as missing."
    notes = []
    if df.shape[1] > max_columns:
        cols = share.sort_values(ascending=False).index[:max_columns]
        df = df[[c for c in df.columns if c in set(cols)]]
        notes.append(f"the {max_columns} columns with most gaps")
    varying = [c for c in df.columns if 0 < df[c].isna().mean() < 1]
    if view == "Heatmap" and len(varying) < 2:
        return None, "The heatmap needs at least two columns with some, but not all, values missing."
    if view == "Dendrogram" and df.shape[1] < 2:
        return None, "The dendrogram needs at least two columns."
    if view == "Matrix" and len(df) > max_rows:
        step = np.linspace(0, len(df) - 1, max_rows).astype(int)
        df = df.iloc[step]
        notes.append(f"every {len(share) and round(step[1] - step[0]):,}th row, in file order")
    elif view in ("Heatmap", "Dendrogram") and len(df) > 200_000:
        df = df.sample(200_000, random_state=0)
        notes.append("200,000 sampled rows")
    size = {"Matrix": (11, 4.6), "Bar": (11, 4.2), "Heatmap": (max(5, 0.7 * len(varying) + 3), max(3.5, 0.5 * len(varying) + 2)),
            "Dendrogram": (11, 4.2)}[view]
    common = {"figsize": size, "fontsize": 9}
    import missingno as msno

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if view == "Matrix":
            ax = msno.matrix(df, color=(0, 0, 0), sparkline=True, **common)
        elif view == "Bar":
            ax = msno.bar(df, color="black", **common)
        elif view == "Heatmap":
            ax = msno.heatmap(df, cmap="RdBu", **common)
        else:
            ax = msno.dendrogram(df, orientation="top", **common)
    return ax.get_figure(), "Shows " + " and ".join(notes) + "." if notes else ""


def quick_look(df: pd.DataFrame, max_columns: int = 6) -> Figure:
    """One page for a report: histograms with density and a correlation heatmap."""
    import seaborn as sns

    cols = measure_columns(df)[:max_columns]
    if not cols:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "No numeric columns to plot", ha="center", va="center")
        ax.axis("off")
        return fig
    data = df[cols].astype("float64").replace([np.inf, -np.inf], np.nan)
    data = data.sample(20_000, random_state=0) if len(data) > 20_000 else data
    panels = len(cols) + (len(cols) > 1)
    width = min(3, panels)
    rows = int(np.ceil(panels / width))
    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(rows, width, figsize=(4.4 * width, 3.2 * rows), squeeze=False)
    flat = axes.ravel()
    for ax, col in zip(flat, cols):
        v = data[col].dropna()
        lo, hi = v.quantile([0.005, 0.995]) if len(v) else (0, 0)
        v = v[(v >= lo) & (v <= hi)]
        sns.histplot(v, bins=40, color=BLUE, kde=v.nunique() > 10, ax=ax, edgecolor="white", linewidth=0.3)
        ax.set(title=f"{col} (0.5–99.5 percentile)", xlabel="", ylabel="rows")
    if len(cols) > 1:
        sns.heatmap(data.corr(method="spearman"), vmin=-1, vmax=1, cmap="RdBu", annot=len(cols) <= 8, fmt=".2f", ax=flat[len(cols)],
                    cbar=False, annot_kws={"size": 8})
        flat[len(cols)].set_title("Spearman correlation")
    for ax in flat[panels:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def to_png(fig: Figure, dpi: int = 130) -> bytes:
    """PNG bytes; closes the figure so memory is released."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buffer.getvalue()
