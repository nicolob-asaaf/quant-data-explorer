"""The same charts in plain matplotlib, for a computer without Plotly, seaborn or missingno."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib.figure import Figure

from .operations import OperationError
from .parsing import as_datetime
from .profiling import find_time_columns, value_counts

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE = SERIES[0]
BLUES = colors.LinearSegmentedColormap.from_list("blues", ["#eef5fe", "#6aabf1", "#0e3d7e"])
RED_BLUE = colors.LinearSegmentedColormap.from_list("red_blue", ["#dc3c3d", "#efefef", "#1b64be"])


def _axes(title: str, x: str = "", y: str = "", size: tuple[float, float] = (9, 4.2)):  # noqa: ANN202
    fig = Figure(figsize=size, layout="constrained")
    ax = fig.add_subplot()
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(True, color="#e7e7e7", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def _finite(s: pd.Series) -> pd.Series:
    return s.astype("float64").replace([np.inf, -np.inf], np.nan).dropna()


def _groups(df: pd.DataFrame, by: str | None, limit: int = 8) -> list[tuple[str, np.ndarray]]:
    if not by:
        return [("", np.ones(len(df), dtype=bool))]
    values = df[by].astype("string").fillna("(missing)").to_numpy(dtype=object)
    return [(str(v), values == v) for v in sorted(pd.Series(values).value_counts().index[:limit])]


def _legend(ax, by: str | None) -> None:  # noqa: ANN001
    if by:
        ax.legend(title=by, fontsize=8, frameon=False, ncols=4, loc="upper left", bbox_to_anchor=(0, -0.16))


def line(df: pd.DataFrame, x: str, y: str, color: str | None = None, log_y: bool = False, indexed: bool = False) -> Figure:
    from .plots import reduce_line

    fig, ax = _axes(f"{y} over {x}" + (" (first value = 100)" if indexed else ""), x, "index" if indexed else y)
    axis = as_datetime(df[x]) if x in find_time_columns(df[[x]]) else df[x]
    for i, (name, mask) in enumerate(_groups(df, color)):
        part = pd.DataFrame({"x": axis[mask].to_numpy(), "y": df[y][mask].to_numpy(dtype="float64", na_value=np.nan)}).dropna(subset=["x"])
        part = part.sort_values("x", kind="stable")
        if not color and part["x"].duplicated().any():
            part = part.groupby("x", as_index=False)["y"].mean()
        ys = part["y"].to_numpy()
        if indexed and np.isfinite(ys).any():
            ys = 100 * ys / ys[np.isfinite(ys)][0]
        ax.plot(*reduce_line(part["x"].to_numpy(), ys), linewidth=1.2, color=SERIES[i], label=name)
    if log_y:
        ax.set_yscale("log")
    _legend(ax, color)
    return fig


def scatter(df: pd.DataFrame, x: str, y: str, color: str | None = None, log_x: bool = False, log_y: bool = False) -> Figure:
    from .plots import sample_rows

    shown = sample_rows(df.dropna(subset=[x, y]), 8_000, [x, y])
    note = f" ({len(shown):,} of {len(df):,} rows)" if len(shown) < len(df) else ""
    fig, ax = _axes(f"{y} against {x}{note}", x, y, (8, 5))
    for i, (name, mask) in enumerate(_groups(shown, color)):
        ax.scatter(shown[x][mask], shown[y][mask], s=9, alpha=0.5, color=SERIES[i], label=name, linewidths=0)
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    _legend(ax, color)
    return fig


def histogram(df: pd.DataFrame, col: str, log_x: bool = False, log_y: bool = False, color: str | None = None, clip: bool = False) -> Figure:
    v = _finite(df[col])
    v = v[v > 0] if log_x else v
    note = ""
    if clip and v.nunique() > 10:
        lo, hi = v.quantile([0.005, 0.995])
        if hi > lo and ((v < lo) | (v > hi)).any():
            v, note = v[(v >= lo) & (v <= hi)], " (0.5–99.5 percentiles)"
    fig, ax = _axes(f"Distribution of {col}{note}", col, "rows")
    if len(v):
        count = int(np.clip(np.sqrt(len(v)), 10, 60))
        edges = np.geomspace(v.min(), v.max(), count + 1) if log_x and v.max() > v.min() else np.histogram_bin_edges(v, bins=count)
        groups = _groups(df, color, 4)
        data = [_finite(df[col][mask]) for _, mask in groups] if color else [v]
        ax.hist(data, bins=edges, stacked=True, color=SERIES[: len(data)], label=[n for n, _ in groups], edgecolor="white", linewidth=0.3)
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    _legend(ax, color)
    return fig


def density(df: pd.DataFrame, col: str, color: str | None = None, log_x: bool = False) -> Figure:
    from .plots import smooth_density

    fig, ax = _axes(f"Density of {col}", col, "density")
    every = _finite(df[col])
    every = every[every > 0] if log_x else every
    lo, hi = every.quantile([0.005, 0.995])
    grid = np.geomspace(lo, hi, 300) if log_x else np.linspace(lo, hi, 300)
    for i, (name, mask) in enumerate(_groups(df, color, 5)):
        v = _finite(df[col][mask])
        v = v[(v >= lo) & (v <= hi)]
        if v.nunique() > 2:
            ax.plot(grid, smooth_density(np.log(v) if log_x else v, np.log(grid) if log_x else grid), color=SERIES[i], label=name)
    if log_x:
        ax.set_xscale("log")
    _legend(ax, color)
    return fig


def box(df: pd.DataFrame, col: str, by: str | None = None, log_y: bool = False) -> Figure:
    groups = _groups(df, by, 20)
    fig, ax = _axes(f"{col} by {by}" if by else f"Spread of {col}", by or "", col)
    ax.boxplot([_finite(df[col][mask]) for _, mask in groups], widths=0.5, patch_artist=True, boxprops={"facecolor": "#cce3fd", "edgecolor": BLUE},
               medianprops={"color": BLUE}, flierprops={"markersize": 2, "markeredgecolor": BLUE, "alpha": 0.4})
    ax.set_xticks(range(1, len(groups) + 1), [n or col for n, _ in groups], rotation=45 if len(groups) > 8 else 0)
    if log_y:
        ax.set_yscale("log")
    return fig


def bar(df: pd.DataFrame, col: str, value: str | None = None, agg: str = "count", log: bool = False, top: int = 20) -> Figure:
    if value and agg != "count":
        data, label = df.groupby(col, observed=True)[value].agg(agg).sort_values(ascending=False), f"{agg} of {value}"
    else:
        data, label = value_counts(df[col].astype("string").fillna("(missing)")), "rows"
    note = f" (top {top} of {len(data):,})" if len(data) > top else ""
    data = data.head(top)[::-1]
    fig, ax = _axes(f"{label.capitalize()} per {col}{note}", label, "", (8, max(2.5, 0.8 + 0.28 * len(data))))
    ax.barh([str(i)[:40] for i in data.index], data.to_numpy(), color=BLUE)
    if log:
        ax.set_xscale("log")
    return fig


def heatmap(df: pd.DataFrame, x: str, y: str) -> Figure:
    fig, ax = _axes(f"Rows by {x} and {y}", x, y, (7.5, 5))
    ax.grid(False)
    if all(pd.api.types.is_numeric_dtype(df[c]) for c in (x, y)):
        data = df[[x, y]].astype("float64").replace([np.inf, -np.inf], np.nan).dropna()
        image = ax.hist2d(data[x], data[y], bins=50, cmap=BLUES, cmin=1)[3]
    else:
        table = pd.crosstab(df[y].astype(str), df[x].astype(str)).iloc[:25, :25]
        image = ax.imshow(table, cmap=BLUES, aspect="auto")
        ax.set_xticks(range(table.shape[1]), table.columns, rotation=45, ha="right")
        ax.set_yticks(range(table.shape[0]), table.index)
    fig.colorbar(image, ax=ax, label="rows")
    return fig


def _square(table: pd.DataFrame, title: str) -> Figure:
    n = len(table)
    fig, ax = _axes(title, size=(max(4.5, 0.6 * n + 2.5), max(3.5, 0.5 * n + 1.5)))
    ax.grid(False)
    image = ax.imshow(table, cmap=RED_BLUE, vmin=-1, vmax=1)
    ax.set_xticks(range(n), [str(c)[:20] for c in table.columns], rotation=45, ha="right")
    ax.set_yticks(range(n), [str(c)[:20] for c in table.index])
    if n <= 14:
        for i, j in np.ndindex(n, n):
            value = table.iloc[i, j]
            if np.isfinite(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(value) > 0.7 else "#191919")
    fig.colorbar(image, ax=ax)
    return fig


def correlation(df: pd.DataFrame, columns: list[str] | None = None, method: str = "spearman") -> Figure:
    from .plots import measure_columns

    cols = [c for c in columns or measure_columns(df) if df[c].nunique() > 1][:25]
    if len(cols) < 2:
        raise OperationError("Correlation needs two numeric columns that vary.")
    data = df[cols].astype("float64").replace([np.inf, -np.inf], np.nan)
    return _square(data.corr(method=method, min_periods=10), f"{method.capitalize()} correlation")


def rows_over_time(counts: pd.DataFrame, column: str) -> Figure:
    fig, ax = _axes(f"Rows over {column}", column, "rows", (9, 3))
    ax.fill_between(counts["period"], counts["rows"], step="mid", color=BLUE, alpha=0.8)
    ax.set_ylim(0)
    return fig


def missing(df: pd.DataFrame, view: str, max_rows: int = 300, max_columns: int = 40) -> Figure:
    """Matrix, bar or heatmap of the missing values."""
    share = df.isna().mean()
    if df.shape[1] > max_columns:
        keep = set(share.sort_values(ascending=False).index[:max_columns])
        df = df[[c for c in df.columns if c in keep]]
    names = [str(c)[:24] for c in df.columns]
    if view == "Heatmap":
        return _square(df[[c for c in df.columns if 0 < share[c] < 1]].isna().astype(float).corr(), "Do columns go missing together?")
    if view == "Bar":
        fig, ax = _axes("Filled cells per column", "", "rows", (10, 4))
        ax.bar(names, df.notna().sum().to_numpy(), color="black")
    else:
        blocks = min(len(df), max_rows)
        edges = np.linspace(0, len(df), blocks + 1).astype(int)
        filled = np.minimum.reduceat(df.notna().to_numpy().astype(int), edges[:-1], axis=0)  # one gap makes the whole block white
        note = f"; each line stands for about {len(df) // blocks:,} rows, white if any is missing" if blocks < len(df) else ""
        fig, ax = _axes(f"Missing values (white) by position in the file{note}", "", "row", (10, 4.5))
        ax.imshow(filled, aspect="auto", interpolation="nearest", cmap=colors.ListedColormap(["#ffffff", "#000000"]), vmin=0, vmax=1,
                  extent=(-0.5, len(names) - 0.5, len(df), 0))
        for i in range(1, len(names)):
            ax.axvline(i - 0.5, color="white", linewidth=2)
        ax.set_xticks(range(len(names)), names)
    ax.grid(False)
    ax.tick_params(axis="x", rotation=60)
    return fig


def draw_presence(ax, grid: np.ndarray, names: list[str], dates: list[str], size: float = 8) -> None:  # noqa: ANN001
    """Black where an identifier has the date, white where it does not. One line per identifier."""
    tall = 6
    image = np.repeat(grid, tall, axis=0)
    image[::tall] = False  # a thin white line between two identifiers
    ax.imshow(image, cmap="gray_r", vmin=0, vmax=1, aspect="auto", interpolation="nearest", extent=(0, grid.shape[1], len(names), 0))
    step = max(int(np.ceil(len(names) / 50)), 1)
    ax.set_yticks([k + 0.5 for k in range(0, len(names), step)], [n[:18] for n in names[::step]], fontsize=min(size, 260 / max(len(names[::step]), 1) + 2))
    at = sorted({int(k) for k in np.linspace(0, len(dates) - 1, min(6, len(dates)))})
    ax.set_xticks([k + 0.5 for k in at], [dates[k] for k in at], fontsize=size)
    ax.tick_params(length=2)


def days_map(df: pd.DataFrame, entity: str, period: str) -> Figure:
    from .temporal import presence

    grid, names, dates, note = presence(df, entity, period)
    fig = Figure(figsize=(10, max(2.4, 1.2 + 0.17 * len(names))), layout="constrained")
    ax = fig.add_subplot()
    draw_presence(ax, grid, names, dates)
    ax.set_title(f"Which {entity} has which {period}: black = there, white = missing" + (f"\n{note}" if note else ""), loc="left", fontsize=11)
    ax.set_ylabel(entity)
    ax.set_xlabel(period)
    return fig
