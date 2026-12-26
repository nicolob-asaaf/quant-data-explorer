"""Interactive Plotly charts that stay fast on large data.

Histograms, boxes and bars are aggregated from *all* rows before plotting. Scatter
plots are sampled but always keep the extreme points; long lines are reduced with a
min/max method that preserves spikes. Titles say so whenever data was reduced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import plotly.graph_objects as go

from .parsing import as_datetime, is_id_name, is_identifier, is_row_number, is_saved_index, name_tokens, safe_nunique
from .profiling import (
    BOOLEAN, CATEGORICAL, NUMERIC, TEXT, WIDE, columns_of, find_entity_columns, find_time_columns, value_counts,
)



class _Plotly:
    """Imports Plotly the first time a chart needs it."""

    def __getattr__(self, name: str) -> Any:
        import plotly.graph_objects

        return getattr(plotly.graph_objects, name)


if not TYPE_CHECKING:
    go = _Plotly()

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#b5b5b5"
BLUE = SERIES[0]
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = [[0.0, "#dc3c3d"], [0.25, "#ef9d9e"], [0.5, "#efefef"], [0.75, "#84b9f3"], [1.0, "#1b64be"]]
MAX_POINTS, MAX_LINE_POINTS, MAX_LINES = 8_000, 3_000, 8

PLOT_TYPES = ["Scatter", "Line", "Histogram", "Distribution", "Box", "Bar", "Heatmap (2D counts)"]


def _style(fig: go.Figure, title: str, x: str = "", y: str = "", note: str = "", height: int = 380, bargap: float = 0.04) -> go.Figure:
    subtitle = f"<br><span style='font-size:12px;color:{MUTED}'>{note}</span>" if note else ""
    fig.update_layout(
        title={"text": f"{title}{subtitle}", "font": {"size": 15, "color": INK}, "x": 0, "xanchor": "left", "yanchor": "top",
               "y": 0.97},
        height=height, margin={"l": 10, "r": 10, "t": 66 if note else 48, "b": 10},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font={"family": "system-ui, -apple-system, Segoe UI, sans-serif", "size": 12, "color": MUTED},
        colorway=SERIES, bargap=bargap, hoverlabel={"bgcolor": "#ffffff", "font": {"color": INK}},
        legend={"orientation": "h", "yanchor": "top", "y": -0.2, "x": 0, "title": {"text": ""}},
    )
    fig.update_xaxes(title=x, gridcolor=GRID, linecolor=AXIS, zeroline=False, automargin=True)
    fig.update_yaxes(title=y, gridcolor=GRID, linecolor=AXIS, zeroline=False, automargin=True)
    return fig


def message_figure(text: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=text, showarrow=False, font={"size": 14, "color": MUTED})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, "", height=220)


def _finite(s: pd.Series) -> pd.Series:
    return s.astype("float64").replace([np.inf, -np.inf], np.nan).dropna()


def sample_rows(df: pd.DataFrame, n: int, keep_extremes: list[str] | None = None, seed: int = 0) -> pd.DataFrame:
    """Random sample that also keeps the 25 lowest and highest rows of the given columns."""
    if len(df) <= n:
        return df
    chosen = set(np.random.default_rng(seed).choice(len(df), n, replace=False).tolist())
    for col in keep_extremes or []:
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            v = df[col].to_numpy(dtype="float64", na_value=np.nan)
            v = np.where(np.isfinite(v), v, np.nan)
            ok = np.flatnonzero(~np.isnan(v))
            if len(ok) > 50:
                order = ok[np.argpartition(v[ok], [25, len(ok) - 25])]
                chosen.update(order[:25].tolist() + order[-25:].tolist())
    return df.iloc[sorted(chosen)]


def reduce_line(x: np.ndarray, y: np.ndarray, n: int = MAX_LINE_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Keep each bucket's minimum and maximum so spikes survive."""
    if len(x) <= n:
        return x, y
    edges = np.linspace(0, len(x), n // 2 + 1).astype(int)
    starts = edges[:-1][np.diff(edges) > 0]
    filled_lo, filled_hi = np.where(np.isnan(y), np.inf, y), np.where(np.isnan(y), -np.inf, y)
    buckets = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(x))))
    lo, hi = np.minimum.reduceat(filled_lo, starts), np.maximum.reduceat(filled_hi, starts)
    keep = {0, len(x) - 1}
    for extreme, values in ((lo, filled_lo), (hi, filled_hi)):
        hits = np.flatnonzero(values == extreme[buckets])
        _, first = np.unique(buckets[hits], return_index=True)
        keep.update(hits[first].tolist())
    keep.update(np.flatnonzero(np.isnan(y))[:n].tolist())  # so that gaps stay visible
    idx = np.array(sorted(keep))
    return x[idx], y[idx]


def _color_groups(df: pd.DataFrame, color: str, limit: int = MAX_LINES) -> list[tuple[str, np.ndarray, str]]:
    """(label, mask, colour) for the largest groups; the rest are pooled as 'Other'."""
    values = df[color].astype("string").fillna("(missing)").to_numpy(dtype=object)
    counts = pd.Series(values).value_counts()
    top = sorted(counts.index[:limit])
    groups = [(str(v), values == v, SERIES[i % len(SERIES)]) for i, v in enumerate(top)]
    if len(counts) > limit:
        groups.append((f"Other ({len(counts) - limit})", ~np.isin(values, top), OTHER))
    return groups


# --------------------------------------------------------------------------- one variable
def histogram(df: pd.DataFrame, col: str, bins: int | None = None, log_x: bool = False, log_y: bool = False,
              color: str | None = None, clip: bool = False) -> go.Figure:
    """Histogram of all rows. ``clip`` limits the range to the 0.5-99.5 percentiles."""
    v = _finite(df[col])
    notes = []
    if log_x:
        dropped = int((v <= 0).sum())
        v = v[v > 0]
        if dropped:
            notes.append(f"{dropped:,} values ≤ 0 left out of the log scale")
    if v.empty:
        return message_figure(f"No values to plot for {col}.")
    if clip and v.nunique() > 10:
        lo, hi = v.quantile([0.005, 0.995])
        outside = int(((v < lo) | (v > hi)).sum())
        if outside and hi > lo:
            v = v[(v >= lo) & (v <= hi)]
            notes.append(f"{outside:,} values beyond the 0.5–99.5 percentiles not shown")
    work = np.log10(v) if log_x else v
    integer = not log_x and (v == v.round()).all() and v.max() - v.min() <= 60
    if integer:
        edges = np.arange(v.min() - 0.5, v.max() + 1.5)
    else:
        n = bins or int(np.clip(np.sqrt(len(v)), 10, 60))
        edges = np.histogram_bin_edges(work, bins=n)
    fig = go.Figure()
    shown = 10**edges if log_x else edges
    centers = (shown[:-1] * shown[1:]) ** 0.5 if log_x else (shown[:-1] + shown[1:]) / 2
    groups = _color_groups(df.loc[v.index] if df.index.is_unique else df, color, 3) if color and df.index.is_unique else [
        ("", np.ones(len(v), bool), BLUE)]
    for label, mask, shade in groups:
        counts = np.histogram(work.to_numpy()[mask], bins=edges)[0]
        fig.add_bar(x=centers, y=counts, width=np.diff(shown) * 0.96, name=label, marker_color=shade,
                    customdata=np.stack([shown[:-1], shown[1:]], axis=1),
                    hovertemplate="%{customdata[0]:.5g} to %{customdata[1]:.5g}<br>%{y:,} rows<extra>" + label + "</extra>")
    fig.update_layout(barmode="stack", showlegend=bool(color))
    _style(fig, f"Distribution of {col}", col, "rows", "; ".join(notes))
    if log_x:
        fig.update_xaxes(type="log")
    if log_y:
        fig.update_yaxes(type="log")
    return fig


def smooth_density(values: pd.Series, grid: np.ndarray) -> np.ndarray:
    """Gaussian kernel density with Scott's bandwidth, computed on a fine histogram."""
    v = np.asarray(values, dtype="float64")
    width = max(v.std(ddof=1) * len(v) ** -0.2, 1e-12)
    counts, edges = np.histogram(v, bins=min(2_000, max(200, len(v))))
    centers = (edges[:-1] + edges[1:]) / 2
    used = counts > 0
    z = (grid[:, None] - centers[used][None, :]) / width
    return (np.exp(-0.5 * z**2) * counts[used]).sum(axis=1) / (len(v) * width * np.sqrt(2 * np.pi))


def distribution(df: pd.DataFrame, col: str, color: str | None = None, log_x: bool = False) -> go.Figure:
    """Smoothed density (KDE), per group if asked."""
    fig, notes = go.Figure(), []
    groups = _color_groups(df, color, 5) if color else [("", np.ones(len(df), bool), BLUE)]
    everything = _finite(df[col])
    everything = everything[everything > 0] if log_x else everything
    if everything.nunique() < 3:
        return message_figure(f"{col} has too few distinct values for a density.")
    lo, hi = everything.quantile([0.005, 0.995])
    if hi > lo and (everything.max() > hi or everything.min() < lo):
        notes.append("axis limited to the 0.5–99.5 percentiles")
    if not hi > lo:
        lo, hi = everything.min(), everything.max()
    grid = np.geomspace(lo, hi, 300) if log_x else np.linspace(lo, hi, 300)
    for label, mask, shade in groups:
        v = _finite(df.loc[mask, col])
        v = v[v > 0] if log_x else v
        if v.nunique() < 3:
            continue
        v = v.sample(20_000, random_state=0) if len(v) > 20_000 else v
        inside = v[(v >= lo) & (v <= hi)]
        base = inside if inside.nunique() >= 3 else v
        density = smooth_density(np.log(base) if log_x else base, np.log(grid) if log_x else grid)
        fig.add_scatter(x=grid, y=density, mode="lines", name=label, line={"width": 2, "color": shade},
                        fill=None if color else "tozeroy", fillcolor="rgba(37,125,224,0.12)",
                        hovertemplate="%{x:.5g}<br>density %{y:.3g}<extra>" + label + "</extra>")
    if not fig.data:
        return message_figure(f"Too few distinct values of {col} per group for a density.")
    fig.update_layout(showlegend=bool(color))
    _style(fig, f"Density of {col}", col, "density", "; ".join(notes))
    if log_x:
        fig.update_xaxes(type="log")
    return fig


def box(df: pd.DataFrame, col: str, by: str | None = None, log_y: bool = False, max_groups: int = 20) -> go.Figure:
    """Box plot from full-data quartiles; at most 200 of the most extreme points per box are drawn."""
    s, note = df[col].astype("float64").replace([np.inf, -np.inf], np.nan), ""
    if log_y:
        s, note = s.where(s > 0), "values ≤ 0 left out of the log scale" if (s <= 0).any() else ""
    if by:
        labels = df[by].astype("string").fillna("(missing)")
        counts = labels.value_counts()
        names = sorted(counts.index[:max_groups])
        if len(counts) > max_groups:
            note = f"the {max_groups} largest of {len(counts):,} groups"
        parts = [(str(n), s[(labels == n).to_numpy()].dropna()) for n in names]
    else:
        parts = [(col, s.dropna())]
    parts = [(n, v) for n, v in parts if len(v)]
    if not parts:
        return message_figure(f"No values to plot for {col}.")
    stats, ox, oy = [], [], []
    for name, v in parts:
        q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
        reach = 1.5 * (q3 - q1)
        inner = v[(v >= q1 - reach) & (v <= q3 + reach)]
        stats.append((q1, med, q3, inner.min(), inner.max(), v.mean()))
        beyond = v[(v < q1 - reach) | (v > q3 + reach)]
        if len(beyond) > 200:
            beyond = beyond.loc[(beyond - med).abs().sort_values(ascending=False).index[:200]] if beyond.index.is_unique \
                else beyond.head(200)
        ox += [name] * len(beyond)
        oy += beyond.tolist()
    q1, med, q3, lo, hi, mean = map(list, zip(*stats))
    fig = go.Figure(go.Box(x=[n for n, _ in parts], q1=q1, median=med, q3=q3, lowerfence=lo, upperfence=hi, mean=mean,
                           marker_color=BLUE, line={"width": 1.5}, fillcolor="rgba(37,125,224,0.15)", name=col))
    fig.add_scatter(x=ox, y=oy, mode="markers", marker={"size": 4, "color": BLUE, "opacity": 0.45}, name="beyond 1.5 × IQR",
                    hovertemplate="%{x}<br>%{y:.6g}<extra></extra>")
    fig.update_layout(showlegend=False)
    _style(fig, f"{col} by {by}" if by else f"Spread of {col}", by or "", col, note)
    fig.update_xaxes(type="category")
    if log_y:
        fig.update_yaxes(type="log")
    return fig


def bar(df: pd.DataFrame, col: str, value: str | None = None, agg: str = "count", top: int = 20, log: bool = False) -> go.Figure:
    """Rows per category, or an aggregate of ``value`` per category."""
    if value and agg != "count":
        data = df.groupby(col, observed=True, dropna=False)[value].agg(agg).dropna().sort_values(ascending=False)
        label = f"{agg} of {value}"
    else:
        data, label = value_counts(df[col].astype("string").fillna("(missing)")), "rows"
    if data.empty:
        return message_figure(f"No values to plot for {col}.")
    note = f"top {top} of {len(data):,} categories" if len(data) > top else ""
    data = data.head(top)[::-1]
    fig = go.Figure(go.Bar(x=data.to_numpy(), y=[str(i)[:40] for i in data.index], orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}<br>%{x:,.6g}<extra></extra>"))
    _style(fig, f"{label.capitalize()} per {col}", label, "", note, bargap=0.25, height=max(240, min(620, 110 + 24 * len(data))))
    fig.update_yaxes(type="category", showgrid=False)
    if log:
        fig.update_xaxes(type="log")
    return fig


# --------------------------------------------------------------------------- two variables and more
def hover_columns(df: pd.DataFrame, exclude: list[str]) -> list[str]:
    """A few columns that say which row a point is."""
    picks = find_time_columns(df)[:1] + find_entity_columns(df)[:1] + [c for c in df.columns if is_id_name(c)]
    return [c for c in dict.fromkeys(picks) if c not in exclude][:3]


def scatter(df: pd.DataFrame, x: str, y: str, color: str | None = None, log_x: bool = False, log_y: bool = False,
            max_points: int = MAX_POINTS) -> go.Figure:
    """Scatter plot. ``customdata[0]`` holds the row label so the app can look points up."""
    used = [c for c in dict.fromkeys([x, y, color]) if c]
    keep = df[[x, y]].notna().all(axis=1)
    for col, log in ((x, log_x), (y, log_y)):
        if log and pd.api.types.is_numeric_dtype(df[col]):
            keep &= (df[col] > 0).fillna(False)
    data = df[keep.astype(bool)]
    if data.empty:
        return message_figure("No rows have both values.")
    shown = sample_rows(data, max_points, [x, y])
    note = f"{len(shown):,} of {len(data):,} rows: a random sample plus the extremes" if len(shown) < len(data) else ""
    extra = hover_columns(df, used)
    fig = go.Figure()
    groups = _color_groups(shown, color) if color else [("", np.ones(len(shown), bool), BLUE)]
    for label, mask, shade in groups:
        part = shown[mask]
        custom = np.column_stack([part.index.to_numpy(dtype=object), *(part[c].astype(str) for c in extra)])
        lines = "".join(f"<br>{c}: %{{customdata[{i + 1}]}}" for i, c in enumerate(extra))
        fig.add_trace(go.Scattergl(
            x=part[x], y=part[y], mode="markers", name=label, customdata=custom,
            marker={"size": 6, "color": shade, "opacity": 0.55 if len(shown) > 500 else 0.8},
            hovertemplate=f"{x}: %{{x}}<br>{y}: %{{y}}{lines}<br>row %{{customdata[0]}}<extra>{label}</extra>"))
    fig.update_layout(showlegend=bool(color), dragmode="zoom")
    _style(fig, f"{y} against {x}", x, y, note, height=460)
    if log_x:
        fig.update_xaxes(type="log")
    if log_y:
        fig.update_yaxes(type="log")
    return fig


def line(df: pd.DataFrame, x: str, y: str, color: str | None = None, log_y: bool = False, indexed: bool = False,
         entities: list[str] | None = None) -> go.Figure:
    """Line chart ordered by ``x``. ``indexed`` rebases every series to 100."""
    is_time = x in find_time_columns(df[[x]])
    axis = as_datetime(df[x]) if is_time else df[x]
    frame = pd.DataFrame({"x": axis.to_numpy(), "y": df[y].to_numpy(dtype="float64", na_value=np.nan)})
    frame["g"] = df[color].astype("string").fillna("(missing)").to_numpy(dtype=object) if color else ""
    frame = frame[frame["x"].notna()].replace([np.inf, -np.inf], np.nan)
    if log_y:
        frame["y"] = frame["y"].where(frame["y"] > 0)
    if frame["y"].notna().sum() == 0:
        return message_figure(f"No values to plot for {y}.")
    notes = []
    names = [str(e) for e in entities] if entities else frame["g"].value_counts().index[:MAX_LINES].tolist()
    total = frame["g"].nunique()
    if color and total > len(names):
        notes.append(f"{len(names)} of {total:,} {color} values")
    fig, reduced, averaged = go.Figure(), False, False
    for i, name in enumerate(sorted(names)[:MAX_LINES]):
        part = frame[frame["g"] == name].sort_values("x", kind="stable")
        if part["x"].duplicated().any() and not color:
            part, averaged = part.groupby("x", as_index=False)["y"].mean(), True
        xs, ys = part["x"].to_numpy(), part["y"].to_numpy()
        if indexed and np.isfinite(ys).any():
            base = ys[np.isfinite(ys)][0]
            ys = 100 * ys / base if base else ys
        reduced |= len(xs) > MAX_LINE_POINTS
        xs, ys = reduce_line(xs, ys)
        fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", name=name, line={"width": 1.6, "color": SERIES[i]},
                                   hovertemplate="%{x}<br>%{y:.6g}<extra>" + name + "</extra>"))
    if averaged:
        notes.append(f"rows sharing the same {x} are averaged")
    if reduced:
        notes.append("long series reduced; spikes kept")
    fig.update_layout(showlegend=bool(color))
    _style(fig, f"{y} over {x}" + (" (first value = 100)" if indexed else ""), x, "index" if indexed else y, "; ".join(notes), 420)
    if log_y:
        fig.update_yaxes(type="log")
    return fig


def correlation(df: pd.DataFrame, columns: list[str] | None = None, method: str = "spearman", max_columns: int = 25) -> go.Figure:
    """Correlation heatmap. Spearman by default because outliers distort Pearson."""
    cols = columns or measure_columns(df)
    cols = [c for c in cols if safe_nunique(df[c]) > 1][:max_columns]
    if len(cols) < 2:
        return message_figure("Correlation needs two numeric columns that vary.")
    data = df[cols].astype("float64").replace([np.inf, -np.inf], np.nan)
    data = data.sample(50_000, random_state=0) if len(data) > 50_000 else data
    corr = data.corr(method=method, min_periods=10)
    labels = [str(c)[:24] for c in cols]
    text = corr.round(2).astype(str).replace("nan", "") if len(cols) <= 14 else None
    fig = go.Figure(go.Heatmap(
        z=corr.to_numpy(), x=labels, y=labels, zmin=-1, zmax=1, colorscale=DIVERGING, xgap=2, ygap=2,
        text=text, texttemplate="%{text}" if text is not None else None, colorbar={"thickness": 10, "outlinewidth": 0},
        hovertemplate="%{y} × %{x}<br>%{z:.3f}<extra></extra>"))
    _style(fig, f"{method.capitalize()} correlation", height=max(340, 90 + 30 * len(cols)),
           note="measured on 50,000 sampled rows" if len(df) > 50_000 else "")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


def pairplot(df: pd.DataFrame, columns: list[str], color: str | None = None) -> go.Figure:
    """Scatter matrix for 2 to 6 numeric columns."""
    cols = columns[:6]
    if len(cols) < 2:
        return message_figure("Choose at least two numeric columns.")
    shown = sample_rows(df.dropna(subset=cols), 2_000, cols)
    fig = go.Figure()
    groups = _color_groups(shown, color, 3) if color else [("", np.ones(len(shown), bool), BLUE)]
    for label, mask, shade in groups:
        part = shown[mask]
        fig.add_trace(go.Splom(dimensions=[{"label": str(c)[:18], "values": part[c]} for c in cols], name=label,
                               marker={"size": 3, "color": shade, "opacity": 0.5}, diagonal_visible=False, showupperhalf=False))
    fig.update_layout(showlegend=bool(color))
    note = f"{len(shown):,} of {len(df):,} rows" if len(shown) < len(df) else ""
    return _style(fig, "Pairs of numeric columns", note=note, height=160 * len(cols) + 80)


def density_heatmap(df: pd.DataFrame, x: str, y: str) -> go.Figure:
    """Counts on a grid: readable where a scatter plot turns into a blob."""
    data = df[[x, y]].astype("float64").replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        return message_figure("No rows have both values.")
    limits = [data[c].quantile([0.005, 0.995]).tolist() for c in (x, y)]
    limits = [[a, b] if b > a else [data[c].min() - 0.5, data[c].max() + 0.5] for (a, b), c in zip(limits, (x, y))]
    counts, ex, ey = np.histogram2d(data[x], data[y], bins=50, range=limits)
    z = np.where(counts.T == 0, np.nan, counts.T)
    fig = go.Figure(go.Heatmap(x=(ex[:-1] + ex[1:]) / 2, y=(ey[:-1] + ey[1:]) / 2, z=z, colorscale=SEQUENTIAL,
                               colorbar={"title": "rows", "thickness": 10, "outlinewidth": 0},
                               hovertemplate=f"{x}: %{{x:.5g}}<br>{y}: %{{y:.5g}}<br>%{{z:,}} rows<extra></extra>"))
    return _style(fig, f"Rows by {x} and {y}", x, y, "limited to the 0.5–99.5 percentiles", 460)


def category_heatmap(df: pd.DataFrame, x: str, y: str) -> go.Figure:
    """Counts for two categorical columns."""
    top = {c: value_counts(df[c]).index[:25] for c in (x, y)}
    part = df[df[x].isin(top[x]) & df[y].isin(top[y])]
    table = pd.crosstab(part[y].astype(str), part[x].astype(str))
    if table.empty:
        return message_figure("No rows have both values.")
    fig = go.Figure(go.Heatmap(x=table.columns, y=table.index, z=table.to_numpy(), colorscale=SEQUENTIAL, xgap=2, ygap=2,
                               colorbar={"title": "rows", "thickness": 10, "outlinewidth": 0},
                               hovertemplate=f"{x}: %{{x}}<br>{y}: %{{y}}<br>%{{z:,}} rows<extra></extra>"))
    _style(fig, f"Rows by {x} and {y}", x, y, height=max(320, 100 + 24 * len(table)))
    fig.update_xaxes(type="category", showgrid=False)
    fig.update_yaxes(type="category", showgrid=False)
    return fig


# --------------------------------------------------------------------------- time and missingness
def rows_over_time(counts: pd.DataFrame, column: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=counts["period"], y=counts["rows"], marker_color=BLUE,
                           hovertemplate="%{x}<br>%{y:,} rows<extra></extra>"))
    return _style(fig, f"Rows over {column}", column, "rows", height=260)


def coverage_chart(cover: pd.DataFrame, entity: str, limit: int = 40) -> go.Figure:
    """First to last date per identifier, worst coverage first."""
    part = cover.head(limit)[::-1]
    names = part[entity].astype(str)
    fig = go.Figure()
    span = (pd.to_datetime(part["last"]) - pd.to_datetime(part["first"])).dt.total_seconds() * 1000
    fig.add_bar(base=part["first"], x=span, y=names, orientation="h", marker_color=BLUE,
                customdata=np.column_stack([part["first"].astype(str), part["last"].astype(str), part["missing"], part["coverage %"]]),
                hovertemplate="%{y}<br>%{customdata[0]} to %{customdata[1]}<br>%{customdata[2]} missing, "
                              "%{customdata[3]}% covered<extra></extra>")
    note = f"the {limit} with the lowest coverage, of {len(cover):,}" if len(cover) > limit else ""
    _style(fig, f"Life span of each {entity}", "", "", note, height=max(220, 90 + 20 * len(part)), bargap=0.5)
    fig.update_xaxes(type="date")
    fig.update_yaxes(type="category", showgrid=False)
    return fig


def missing_map(df: pd.DataFrame, max_columns: int = 40, blocks: int = 200) -> go.Figure:
    """Share of missing values by position in the file. Vertical runs show when data stops."""
    share = df.isna().mean()
    cols = share[share > 0].sort_values(ascending=False).index[:max_columns].tolist()
    if not cols:
        return message_figure("No missing values.")
    n = min(blocks, len(df))
    edges = np.linspace(0, len(df), n + 1).astype(int)
    mask = df[cols].isna().to_numpy(dtype="float64")
    z = 100 * np.add.reduceat(mask, edges[:-1], axis=0) / np.diff(edges)[:, None]
    fig = go.Figure(go.Heatmap(z=z.T, x=edges[:-1], y=[str(c)[:30] for c in cols], zmin=0, zmax=100,
                               colorscale=[[0, "#f3f3f3"], [0.001, "#cce3fd"], [0.5, "#338ced"], [1, "#0e3d7e"]],
                               colorbar={"title": "% missing", "thickness": 10, "outlinewidth": 0}, ygap=2,
                               hovertemplate="%{y}<br>from row %{x:,}<br>%{z:.1f}% missing<extra></extra>"))
    _style(fig, "Where values are missing", "position in the file", "", height=max(240, 100 + 24 * len(cols)))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


# --------------------------------------------------------------------------- automatic choice
def measure_columns(df: pd.DataFrame) -> list[str]:
    """Numeric columns that measure something: no identifiers, dates or constants."""
    if df.shape[1] > WIDE:
        df = df.iloc[:, :WIDE]
    times, out = set(find_time_columns(df)), []
    seen: dict[tuple, list[str]] = {}  # columns that start alike, to compare only likely copies
    for col in columns_of(df, NUMERIC):
        if col in times or is_identifier(df[col], col) or is_row_number(df[col]) or is_saved_index(df[col], col) or safe_nunique(df[col]) < 2:
            continue
        alike = seen.setdefault(tuple(df[col].head(20).fillna(0).tolist()), [])
        if any(df[col].equals(df[o]) for o in alike):
            continue
        alike.append(col)
        out.append(col)
    return out


def _measure_rank(col: str) -> int:
    return 0 if name_tokens(col) & {"close", "price", "px", "mid", "last", "value"} else 1


def main_measure(df: pd.DataFrame) -> str | None:
    """The numeric column most likely to be of interest first."""
    measures = measure_columns(df)
    return min(measures, key=_measure_rank) if measures else None


def _spiky(s: pd.Series) -> bool:
    """Positive values with extremes so large that a linear axis would flatten the rest."""
    v = _finite(s)
    return bool(len(v) > 20 and v.min() > 0 and v.skew() > 2 and v.max() / v.median() > 20)


@dataclass
class AutoPlot:
    title: str
    why: str
    figure: go.Figure


def auto_plots(df: pd.DataFrame, limit: int = 8) -> list[AutoPlot]:
    """A short set of charts chosen from the data's structure, each with its reason."""
    out: list[AutoPlot] = []
    if df.empty:
        return out
    if df.shape[1] > WIDE:
        df = df.iloc[:, :WIDE]
    times, entities, measures = find_time_columns(df), find_entity_columns(df), measure_columns(df)
    entity = next((e for e in entities if value_counts(df[e]).median() >= 5), None)
    preferred = sorted(measures, key=_measure_rank)
    if times and preferred:
        wild = _spiky(df[preferred[0]])
        levels = df.groupby(entity, observed=True)[preferred[0]].median().abs() if entity else pd.Series(dtype=float)
        many = bool(len(levels) > 1 and levels.min() > 0 and levels.max() > 3 * levels.min())  # otherwise the levels already compare
        out.append(AutoPlot("Over time", "Shows level shifts, spikes and gaps." + (" Rebased so that series compare." if many else "")
                            + (" Log scale, because of extreme spikes." if wild else ""),
                            line(df, times[0], preferred[0], entity, log_y=wild, indexed=many and bool((df[preferred[0]].dropna() > 0).all()))))
    by_shape = sorted(measures, key=lambda c: -abs(_finite(df[c]).skew() or 0) if len(_finite(df[c])) > 3 else 0)
    chosen = list(dict.fromkeys(preferred[:2] + by_shape[:2]))[:3]
    for col in chosen:
        log = _spiky(df[col])
        out.append(AutoPlot(f"Distribution of {col}", "Log scale, because a few values are far larger than the rest." if log
                            else "Shape, spread and suspicious spikes.", histogram(df, col, log_x=log, clip=not log)))
    if entity and preferred and safe_nunique(df[entity]) <= 20:
        out.append(AutoPlot("Between groups", "Compares levels and extremes across identifiers.", box(df, preferred[0], entity, log_y=_spiky(df[preferred[0]]))))
    elif chosen:
        out.append(AutoPlot("Extremes", "Points beyond the whiskers deserve a look.", box(df, chosen[0])))
    if len(measures) >= 3:
        out.append(AutoPlot("Relationships", "Strong pairs may be redundant or worth a scatter plot.", correlation(df, measures)))
    if len(measures) == 2:
        out.append(AutoPlot("Relationship", "The only pair of numeric columns.", scatter(df, measures[0], measures[1])))
    if df.isna().to_numpy().any():
        out.append(AutoPlot("Missing values", "Blocks suggest an outage; scattered cells suggest random loss.", missing_map(df)))
    cats = [c for c in columns_of(df, CATEGORICAL, BOOLEAN) if 2 <= safe_nunique(df[c]) <= 50 and c not in times]
    for col in cats[:2]:
        out.append(AutoPlot(f"Categories of {col}", "Balance between groups, and odd spellings.", bar(df, col)))
    return out[:limit]


def auto_basic(df: pd.DataFrame) -> list[Any]:
    """A shorter automatic set in matplotlib."""
    from . import basic

    if df.empty:
        return []
    df = df.iloc[:, :WIDE]
    times, main, measures = find_time_columns(df), main_measure(df), measure_columns(df)
    entity = next((e for e in find_entity_columns(df) if value_counts(df[e]).median() >= 5), None)
    out = []
    if main:
        log = _spiky(df[main])
        if times:
            out.append(basic.line(df, times[0], main, entity, log_y=log))
        out.append(basic.histogram(df, main, log_x=log, clip=not log))
        if entity and safe_nunique(df[entity]) <= 20:
            out.append(basic.box(df, main, entity, log_y=log))
    if len(measures) > 1:
        out.append(basic.correlation(df, measures))
    if df.isna().to_numpy().any():
        out.append(basic.missing(df, "Matrix"))
    cats = [c for c in columns_of(df, CATEGORICAL, BOOLEAN) if 2 <= safe_nunique(df[c]) <= 50 and c not in times]
    out += [basic.bar(df, c) for c in cats[:2]]
    return out


def text_or_category_columns(df: pd.DataFrame, max_unique: int = 200) -> list[str]:
    """Columns usable for colour or grouping."""
    return [c for c in columns_of(df, CATEGORICAL, BOOLEAN, TEXT) if 1 < safe_nunique(df[c]) <= max_unique]
