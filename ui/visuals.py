"""Section 4: charts chosen automatically, and a builder for everything else."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from qde import plots, static
from qde.cleaning import Dataset
from qde.profiling import NUMERIC, columns_of, find_entity_columns, find_time_columns

from . import state as S


def render(ds: Dataset) -> None:
    if ds.current.empty:
        st.info("There are no rows to plot.")
        return
    view = S.nav("View", ["Suggested charts", "Plot builder", "Correlation & pairs", "Missing values"], "visuals:view")
    {"Suggested charts": _suggested, "Plot builder": _builder, "Correlation & pairs": _pairs, "Missing values": _missing}[view](ds)


def _suggested(ds: Dataset) -> None:
    with st.spinner("Choosing charts…"):
        items = S.get_auto_plots(ds.current, ds.version)
    if not items:
        st.info("No column lends itself to a chart. Convert text columns under Cleaning first, or use the plot builder.")
        return
    for i in range(0, len(items), 2):
        for j, (cell, item) in enumerate(zip(st.columns(2), items[i:i + 2])):
            with cell, st.container(border=True):
                S.chart(item.figure, f"auto:{i + j}")
                st.caption(S.md(item.why))
    if st.button("Prepare a static summary (PNG)", icon=":material/image:"):
        st.download_button("Download PNG", static.to_png(static.quick_look(ds.current)), f"{ds.name}_summary.png", "image/png")


def _builder(ds: Dataset) -> None:
    df = ds.current
    numeric, times, everything = columns_of(df, NUMERIC), find_time_columns(df), list(df.columns)
    measures = plots.measure_columns(df) or numeric
    main = plots.main_measure(df)
    measures = [main, *(m for m in measures if m != main)] if main else measures
    entities = find_entity_columns(df)
    groups = plots.text_or_category_columns(df)
    a, b, c, d = st.columns(4)
    kind = S.select("Plot", plots.PLOT_TYPES, "builder:kind", ds, "Line" if times and measures else "Scatter", where=a)
    x = y = color = None
    log_x = log_y = indexed = False
    agg, bins, picked = "count", None, None

    if kind == "Scatter":
        x = S.select("X", everything, "builder:x", ds, measures[0] if measures else None, where=b)
        y = S.select("Y", everything, "builder:y", ds, measures[1] if len(measures) > 1 else None, where=c)
        color = S.select("Color", groups, "builder:color", ds, optional=True, where=d)
    elif kind == "Line":
        x = S.select("X", times + [n for n in numeric if n not in times] or everything, "builder:lx", ds, where=b)
        y = S.select("Y", numeric, "builder:ly", ds, measures[0] if measures else None, where=c)
        color = S.select("One line per", list(dict.fromkeys(entities + groups)), "builder:lc", ds, entities[0] if entities else None,
                         optional=True, where=d)
    elif kind in ("Histogram", "Distribution"):
        x = S.select("X", numeric, "builder:hx", ds, measures[0] if measures else None, where=b)
        color = S.select("Color", groups, "builder:hc", ds, optional=True, where=c)
        if kind == "Histogram":
            bins = d.slider("Bins", 5, 200, 50, key=f"w:{ds.name}:builder:bins")
    elif kind == "Box":
        y = S.select("Values", numeric, "builder:by", ds, measures[0] if measures else None, where=b)
        x = S.select("Group by", groups, "builder:bx", ds, optional=True, where=c)
    elif kind == "Bar":
        x = S.select("Category", list(dict.fromkeys(groups + everything)), "builder:cx", ds, where=b)
        agg = S.select("Show", ["count", "sum", "mean", "median", "min", "max"], "builder:agg", ds, where=c)
        y = S.select("Of", numeric, "builder:cy", ds, where=d) if agg != "count" else None
    else:
        x = S.select("X", everything, "builder:x2", ds, measures[0] if measures else None, where=b)
        y = S.select("Y", everything, "builder:y2", ds, measures[1] if len(measures) > 1 else None, where=c)

    e, f, g, _ = st.columns(4)
    if kind in ("Scatter", "Histogram", "Distribution"):
        log_x = e.toggle("Log X", key=f"w:{ds.name}:builder:logx")
    if kind in ("Scatter", "Line", "Histogram", "Box", "Bar"):
        log_y = f.toggle("Log values" if kind in ("Box", "Bar") else "Log Y", key=f"w:{ds.name}:builder:logy")
    if kind == "Line":
        indexed = g.toggle("Start at 100", key=f"w:{ds.name}:builder:indexed", help="Rebases each line to compare relative moves.")
        if color:
            values = S.get_uniques(df, ds.version, color)
            if values and len(values) > 1:
                picked = S.multi(f"Lines (up to {plots.MAX_LINES}; empty = largest)", values, f"builder:lines:{color}", ds,
                                 max_selections=plots.MAX_LINES)

    with st.expander("Filter observations"):
        conditions = S.filter_builder(ds, "plot")
    data = S.filtered(ds, conditions)
    if conditions:
        st.caption(f"{len(data):,} of {len(df):,} rows after filtering.")
    needed = {"Scatter": (x, y), "Line": (x, y), "Box": (y,), "Heatmap (2D counts)": (x, y)}.get(kind, (x,))
    if any(v is None for v in needed):
        st.info("This plot needs a numeric column. Numbers stored as text can be converted under Cleaning.")
        return
    if data.empty:
        st.info("No rows match the filters.")
        return
    if x is not None and x == y:
        st.info("Choose two different columns.")
        return

    try:
        if kind == "Scatter":
            fig = plots.scatter(data, x, y, color, log_x, log_y)
        elif kind == "Line":
            fig = plots.line(data, x, y, color, log_y, indexed, picked)
        elif kind == "Histogram":
            fig = plots.histogram(data, x, bins, log_x, log_y, color)
        elif kind == "Distribution":
            fig = plots.distribution(data, x, color, log_x)
        elif kind == "Box":
            fig = plots.box(data, y, x, log_y)
        elif kind == "Bar":
            fig = plots.bar(data, x, y, agg, log=log_y)
        elif x in numeric and y in numeric:
            fig = plots.density_heatmap(data, x, y)
        else:
            fig = plots.category_heatmap(data, x, y)
    except (TypeError, ValueError) as exc:
        st.warning(S.md(f"These columns cannot be drawn as {kind.lower()}: {exc}"))
        return

    if kind == "Scatter":
        event = S.chart(fig, "builder:scatter", on_select="rerun", selection_mode=("points", "box", "lasso"))
        _selected(data, event)
    else:
        S.chart(fig, "builder:other")
    st.caption("Drag to zoom, scroll to zoom in and out, double-click to reset."
               + (" Click a point, or use box or lasso select, to list its row below." if kind == "Scatter" else ""))


def _selected(data: pd.DataFrame, event: object) -> None:
    points = event.selection.points if event else []  # type: ignore[attr-defined]
    labels = []
    for point in points:
        custom = point.get("customdata")
        first = custom[0] if isinstance(custom, (list, tuple)) else custom.get("0") if isinstance(custom, dict) else custom
        if first is not None:
            labels.append(first)
    known = [i for i in dict.fromkeys(labels) if i in data.index]
    if known:
        st.markdown(f"**{len(known):,} selected row(s)**")
        S.table(data.loc[known], limit=500)


def _pairs(ds: Dataset) -> None:
    df = ds.current
    measures = plots.measure_columns(df)
    if len(measures) < 2:
        st.info("Correlation needs at least two numeric columns that vary.")
        return
    a, b = st.columns([4, 1])
    cols = S.multi("Columns", measures, "pairs:cols", ds, measures[:12], where=a)
    method = S.select("Method", ["spearman", "pearson"], "pairs:method", ds, where=b,
                      help="Spearman uses ranks, so a few extreme values cannot dominate it.")
    if len(cols) < 2:
        st.info("Choose at least two columns.")
        return
    S.chart(plots.correlation(df, cols, method), "pairs:heat")
    if find_time_columns(df):
        st.caption("Levels that trend over time correlate even when unrelated. Compare changes as well "
                   "(Data Explorer → Columns → % change).")
    if st.toggle("Show scatter plots for the first six columns", value=False, key=f"w:{ds.name}:pairs:splom"):
        color = S.select("Color", plots.text_or_category_columns(df), "pairs:color", ds, optional=True)
        S.chart(plots.pairplot(df, cols, color), "pairs:splom")


def _missing(ds: Dataset) -> None:
    df = ds.current
    if not df.isna().to_numpy().any():
        st.success("No cells are marked as missing. Placeholders such as -999 or 'unknown' are listed under Data Quality.")
        return
    view = S.nav("missingno view", list(static.MISSINGNO_VIEWS), "visuals:missingno")
    with st.spinner("Drawing…"):
        png, note = S.get_missing_png(df, ds.version, view)
    st.caption(static.MISSINGNO_VIEWS[view])
    if png:
        st.image(png)
        if note:
            st.caption(note)
        st.download_button("Download PNG", png, f"{ds.name}_missing_{view.lower()}.png", "image/png", icon=":material/download:")
    else:
        st.info(note)
    st.markdown("**Interactive map**")
    S.chart(plots.missing_map(df), "missing:map")
