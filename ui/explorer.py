"""Section 3: browse, group, reshape, derive columns and study the time axis."""

from __future__ import annotations

import streamlit as st

from qde import operations as ops
from qde import plots, temporal
from qde.cleaning import Dataset
from qde.profiling import (
    BOOLEAN, CATEGORICAL, DATETIME, NUMERIC, TEXT, column_kind, columns_of, find_entity_columns, find_time_columns,
)

from . import state as S


def render(ds: Dataset) -> None:
    if ds.current.empty:
        st.info("The dataset has no rows. Undo the last step in the sidebar to get them back.")
        return
    view = S.nav("Tool", ["Browse & filter", "Group & aggregate", "Pivot & reshape", "Columns", "Time"], "explorer:view")
    {"Browse & filter": _browse, "Group & aggregate": _group, "Pivot & reshape": _reshape, "Columns": _columns, "Time": _time}[view](ds)


def _browse(ds: Dataset) -> None:
    df = ds.current
    how = S.nav("Filter with", ["Conditions", "Expression"], "browse:how")
    result = None
    if how == "Conditions":
        conditions = S.filter_builder(ds, "browse")
        if conditions:
            match = S.select("Rows must match", ["all", "any"], "browse:match", ds) if len(conditions) > 1 else "all"
            result = S.run(lambda: ops.filter_rows(df, conditions, match))
    else:
        text = st.text_input("Expression", key=f"w:{ds.name}:browse:query", placeholder='close > 100 and ticker == "ALFA"',
                             help="pandas query syntax. Put names with spaces in `backticks`.")
        if text.strip():
            result = S.run(lambda: ops.query(df, text))
    a, b, c = st.columns([5, 3, 2])
    columns = S.multi("Columns (empty = all)", df.columns, "browse:columns", ds, where=a)
    order = S.multi("Sort by", df.columns, "browse:sort", ds, where=b)
    down = c.selectbox("Order", ["Ascending", "Descending"], key=f"w:{ds.name}:browse:down") == "Descending"

    steps = [result] if result else []
    if order:
        base = steps[-1].df if steps else df
        sorted_ = S.run(lambda: ops.sort_rows(base, order, not down))
        steps += [sorted_] if sorted_ else []
    if columns:
        base = steps[-1].df if steps else df
        steps.append(ops.select_columns(base, columns))
    if not steps:
        st.caption(f"{len(df):,} rows")
        S.table(df, height=460)
        return
    combined = ops.OpResult(steps[-1].df, " ".join(s.message for s in steps), "\n".join(s.code for s in steps))
    S.result_panel(ds, combined, "browse", f"{ds.name} filtered", show_change=False)


def _group(ds: Dataset) -> None:
    df = ds.current
    entities, times, numeric = find_entity_columns(df), find_time_columns(df), columns_of(df, NUMERIC)
    a, b, c = st.columns([3, 3, 3])
    default = entities[:1] or columns_of(df, CATEGORICAL, BOOLEAN)[:1]
    by = S.multi("Group by", df.columns, "group:by", ds, default, where=a)
    values = S.multi("Values", [c for c in df.columns if c not in by], "group:values", ds,
                     [c for c in plots.measure_columns(df) if c not in by][:1], where=b)
    funcs = S.multi("Aggregations", ops.AGGREGATIONS, "group:funcs", ds, ["count", "mean", "std", "min", "max"] if numeric else ["count"], where=c)
    period = None
    time = next((t for t in times if t in by), None)
    if time:
        names = {"No, each timestamp": None, "Day": "D", "Week": "W", "Month": "M", "Quarter": "Q", "Year": "Y"}
        period = names[S.select(f"Group {time} by period", list(names), "group:period", ds)]
    if not by:
        st.info("Choose at least one column to group by.")
        return
    result = S.run(lambda: ops.group_aggregate(df, by, values, funcs, period, time))
    S.result_panel(ds, result, "group", f"{ds.name} by {', '.join(by)}", allow_apply=False)


def _reshape(ds: Dataset) -> None:
    df = ds.current
    how = S.nav("Reshape", ["Pivot (long to wide)", "Unpivot (wide to long)"], "reshape:how")
    if how.startswith("Pivot"):
        entities, times, measures = find_entity_columns(df), find_time_columns(df), plots.measure_columns(df)
        a, b, c, d = st.columns(4)
        index = S.multi("Rows", df.columns, "pivot:index", ds, times[:1], where=a)
        columns = S.select("Columns", [c for c in df.columns if c not in index], "pivot:columns", ds, entities[0] if entities else None, where=b)
        left = [c for c in df.columns if c not in index and c != columns]
        values = S.select("Values", left, "pivot:values", ds, next((m for m in [plots.main_measure(df), *measures] if m in left), None), where=c)
        func = S.select("Combine with", ops.AGGREGATIONS, "pivot:func", ds, "mean", where=d)
        if not index or columns is None or values is None:
            st.info("Choose rows, columns and values.")
            return
        result = S.run(lambda: ops.pivot(df, index, columns, values, func))
        S.result_panel(ds, result, "pivot", f"{ds.name} pivot", allow_apply=False)
    else:
        measures = plots.measure_columns(df)
        a, b = st.columns(2)
        ids = S.multi("Keep as identifiers", df.columns, "melt:ids", ds, [c for c in df.columns if c not in measures][:3], where=a)
        values = S.multi("Turn into rows", [c for c in df.columns if c not in ids], "melt:values", ds, [m for m in measures if m not in ids][:4], where=b)
        a, b = st.columns(2)
        var = a.text_input("Name for the old column names", "variable", key=f"melt:var:{ds.name}")
        val = b.text_input("Name for the values", "value", key=f"melt:val:{ds.name}")
        if not values:
            st.info("Choose the columns to turn into rows.")
            return
        result = S.run(lambda: ops.unpivot(df, ids, values, var, val))
        S.result_panel(ds, result, "melt", f"{ds.name} long", allow_apply=False)


def _columns(ds: Dataset) -> None:
    df = ds.current
    how = S.nav("Task", ["Transform a column", "New column from an expression", "Keep or remove columns"], "columns:how")
    result = None
    if how == "Transform a column":
        entities, times = find_entity_columns(df), find_time_columns(df)
        measures = plots.measure_columns(df)
        a, b, c, d = st.columns(4)
        column = S.select("Column", df.columns, "transform:column", ds, plots.main_measure(df), where=a)
        kind = column_kind(df[column])
        family = "numeric" if kind == NUMERIC else "datetime" if kind == DATETIME else "text"
        how_ = S.select("Transformation", ops.TRANSFORMS[family], f"transform:how:{family}", ds, where=b)
        by = order = None
        if how_ in ops._ORDERED:
            by = S.select("Within each", [c for c in df.columns if c != column], "transform:by", ds, entities[0] if entities else None, optional=True, where=c)
            order = S.select("Ordered by", [c for c in df.columns if c != by], "transform:order", ds, times[0] if times else None, optional=True, where=d)
        name = st.text_input("Name (empty = automatic)", key=f"w:{ds.name}:transform:name")
        result = S.run(lambda: ops.transform(df, column, how_, by, order, name))
    elif how.startswith("New"):
        a, b = st.columns([1, 3])
        name = a.text_input("Name", key=f"w:{ds.name}:create:name", placeholder="range_pct")
        text = b.text_input("Expression", key=f"w:{ds.name}:create:text", placeholder="(high - low) / close",
                            help="Use column names with + - * / ** and comparisons. Put names with spaces in `backticks`.")
        if name.strip() and text.strip():
            result = S.run(lambda: ops.create_column(df, name, text))
        else:
            st.info("Enter a name and an expression over existing columns.")
    else:
        a, b = st.columns([1, 3])
        keep = a.radio("Action", ["Keep", "Remove"], horizontal=True, key=f"w:{ds.name}:cols:action") == "Keep"
        cols = S.multi("Columns", df.columns, "cols:list", ds, where=b)
        if cols:
            result = S.run(lambda: (ops.select_columns if keep else ops.drop_columns)(df, cols))
    S.result_panel(ds, result, "columns", f"{ds.name} edited")


def _time(ds: Dataset) -> None:
    df = ds.current
    times, entities = find_time_columns(df), find_entity_columns(df)
    if not times:
        st.info("No column looks like a date or timestamp. If one is, convert it under Cleaning → Manual.")
        return
    a, b = st.columns(2)
    time = S.select("Time column", times, "time:column", ds, where=a)
    entity = S.select("Identifier", [c for c in dict.fromkeys(entities + columns_of(df, CATEGORICAL, TEXT)) if c != time], "time:entity", ds,
                      entities[0] if entities else None, optional=True, where=b)
    with st.spinner("Reading the time axis…"):
        r, cover = S.get_time(df, ds.version, time, entity)
    if r.start is None:
        st.warning("No value in this column could be read as a date.")
        return
    fmt = "%Y-%m-%d" if r.start == r.start.normalize() and r.end == r.end.normalize() else "%Y-%m-%d %H:%M:%S"
    c = st.columns(4)
    c[0].metric("First", r.start.strftime(fmt))
    c[1].metric("Last", r.end.strftime(fmt))
    c[2].metric("Frequency", r.frequency)
    c[3].metric("Distinct timestamps", f"{r.unique:,}")
    unexplained = r.unexplained
    ordered = r.sorted_within if entity else r.sorted_overall
    scope = f" within each `{entity}`" if entity else ""
    lines = [
        f"Rows are {'in' if ordered else '**not** in'} time order{scope}" + ("." if ordered else f": {r.out_of_order:,} step(s) backwards."),
        (f"{r.duplicate_keys:,} rows repeat a (`{entity}`, `{time}`) pair." if entity else
         f"{r.repeated:,} rows share a timestamp with an earlier row."),
        f"Gaps: **{len(unexplained):,} unexplained**, {len(r.gaps) - len(unexplained):,} explained by session breaks or probable holidays.",
        f"{r.irregular_pct:.2g}% of the expected steps deviate from the usual spacing.",
    ]
    if r.missing:
        lines.append(f"{r.missing:,} rows have no readable timestamp.")
    st.markdown(S.md("\n".join(f"- {x}" for x in lines)))
    S.chart(plots.rows_over_time(temporal.counts_over_time(df[time]), time), "time:counts")

    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Time between distinct timestamps**")
        st.dataframe(r.deltas, width="stretch", hide_index=True)
    with right:
        st.markdown("**Gaps**")
        if len(r.gaps):
            everything = st.toggle("Include explained gaps", key="w::time:all")
            S.table(r.gaps if everything else unexplained, height=300, hide_index=True)
        else:
            st.caption("None." if not r.frequency.startswith("irregular") else "Not defined for irregular data.")
        st.caption("Holidays are a guess from common US and European closures, not an exchange calendar.")

    if entity and cover is not None and len(cover):
        st.subheader(f"Coverage by {entity}")
        if cover["coverage %"].median() < 50:
            st.info(S.md(f"The `{entity}` values rarely share a timestamp, as in tick data, so 'missing' and 'coverage' mean little here."))
        else:
            st.caption("Expected = timestamps that any identifier has between this one's own first and last. "
                       "Days on which nothing traded are not counted as missing.")
        S.table(cover, height=300, hide_index=True)
        S.chart(plots.coverage_chart(cover, entity), "time:coverage")
        holes = cover[cover["missing"] > 0]
        if len(holes):
            chosen = S.select(f"Missing timestamps of one {entity}", holes[entity].tolist()[:500], f"time:holes:{entity}", ds)
            S.table(temporal.missing_for_entity(df, time, entity, chosen), height=240, hide_index=True)
