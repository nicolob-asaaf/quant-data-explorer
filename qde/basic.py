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


THERE, GONE, QUIET, DARK = "#dbe2eb", "#c8364b", "#66717f", "#1f2a37"  # the accent is much darker than the bars, so it also prints in grey


def days_headline(entity: str, short: int, count: int, total: int) -> str:
    if not short:
        return f"All {count:,} {entity} values have the same {total:,} dates"
    return f"{short:,} of {count:,} {entity} values {'lacks' if short == 1 else 'lack'} dates"


def draw_days(ax, grid: np.ndarray, names: list[str], lacks: list[str], dates: list[str], size: float = 9) -> None:  # noqa: ANN001
    """One calm bar per identifier; only the missing dates have a colour."""
    n, total = grid.shape
    ax.barh(range(n), total, height=0.62, color=THERE)
    y, left, wide = [], [], []
    for k, row in enumerate(grid):
        edges = np.flatnonzero(np.diff(np.r_[True, row, True].astype(int)))
        for a, b in zip(edges[::2], edges[1::2]):
            y.append(k)
            left.append(a)
            wide.append(max(b - a, total / 250))  # a single day stays visible among thousands
    ax.barh(y, wide, left=left, height=0.62, color=GONE)
    ax.set_yticks(range(n), [s[:18] for s in names], fontsize=size)
    for k, (label, text) in enumerate(zip(ax.get_yticklabels(), lacks, strict=True)):
        have = int(grid[k].sum())
        label.set_color(DARK if text else QUIET)
        label.set_fontweight("bold" if text else "normal")
        ax.text(total * 1.015, k, f"{have:,} of {total:,}", va="center", fontsize=size, color=GONE if text else QUIET, fontweight="bold" if text else "normal")
    at = range(0, total, max(total // 6, 1))
    ax.set_xticks([k + 0.5 for k in at], [dates[k] for k in at], fontsize=size, color=QUIET)
    ax.set_xlim(0, total)
    ax.set_ylim(n - 0.4, -0.6)
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)


def days_map(df: pd.DataFrame, entity: str, period: str) -> Figure:
    """The chart for a slide: a headline, one bar per identifier, and what is missing in colour."""
    from .temporal import days_table, presence

    grid, shown, dates = presence(df, entity, period)
    table, total = days_table(df, entity, period)
    short = int((table["missing"] > 0).sum())
    fig = Figure(figsize=(11, 1.9 + 0.26 * len(shown)), layout="constrained", facecolor="white")
    ax = fig.add_subplot()
    draw_days(ax, grid, shown[entity].astype(str).tolist(), shown["missing days"].tolist(), dates)
    ax.set_xlabel(period, fontsize=9, color=QUIET, labelpad=8)
    ax.set_title(days_headline(entity, short, len(table), total), loc="left", fontsize=16, fontweight="bold", color=DARK, pad=30)
    ax.text(0, 1.0, days_subtitle(shown, entity, len(table)), transform=ax.transAxes, fontsize=10.5, color=QUIET, va="bottom")
    return fig


def days_subtitle(shown: pd.DataFrame, entity: str, count: int) -> str:
    worst = shown[shown["missing"] > 0].head(3)
    text = "; ".join(f"{e} lacks {m if len(m) <= 40 else f'{n:,} dates'}" for e, m, n in zip(worst[entity], worst["missing days"], worst["missing"]))
    more = int((shown["missing"] > 0).sum()) - len(worst)
    out = f"Red = missing. {text}{f' and {more} more' if more > 0 else ''}" if text else "No date is missing"
    return out + (f". The {len(shown)} least complete are shown" if count > len(shown) else "")
