"""Section 1: what is this dataset?"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from qde import plots, profiling
from qde.cleaning import Dataset

from . import state as S


def render(ds: Dataset) -> None:
    df = ds.current
    for note in ds.notes:
        (st.warning if note.startswith("WARNING") else st.info)(S.md(note.removeprefix("WARNING: ")))
    with st.spinner("Reading the structure…"):
        o = S.get_overview(df, ds.version)

    cells = st.columns(5)
    cells[0].metric("Rows", f"{o.rows:,}")
    cells[1].metric("Columns", f"{o.columns:,}")
    cells[2].metric("Missing cells", f"{o.missing_pct:.2f}%", help=f"{o.missing_cells:,} cells")
    cells[3].metric("Duplicate rows", f"{o.duplicate_rows:,}")
    cells[4].metric("Memory", f"{o.memory_mb:,.1f} MB")
    st.markdown(S.md("\n".join(f"- {s}" for s in o.sentences)))
    if df.empty:
        return

    st.subheader("Columns")
    kinds = list(dict.fromkeys(o.summary["kind"]))
    chosen = st.pills("Kind", kinds, selection_mode="multi", key="w::overview:kinds", label_visibility="collapsed") if len(kinds) > 1 else []
    summary = o.summary[o.summary["kind"].isin(chosen)] if chosen else o.summary
    st.dataframe(summary, width="stretch", hide_index=True, height=min(560, 38 + 35 * len(summary)), column_config={
        "looks like": st.column_config.TextColumn(width="medium"),
        "missing %": st.column_config.ProgressColumn("missing %", min_value=0, max_value=100, format="%.2f%%"),
        "unique %": st.column_config.NumberColumn(format="%.2f"),
    })

    st.subheader("Rows")
    a, b = st.columns([3, 2], vertical_alignment="bottom")
    with a:
        view = S.nav("Rows", ["First", "Last", "Random", "From row…"], "overview:rows")
    n = b.slider("How many", 5, 200, 10, 5, key="w::overview:n")
    if view == "First":
        rows = df.head(n)
    elif view == "Last":
        rows = df.tail(n)
    elif view == "Random":
        st.button("Draw again", key="overview:redraw", icon=":material/refresh:")
        rows = df.sample(min(n, len(df)))
    else:
        start = st.number_input("First row position", 0, max(len(df) - 1, 0), 0, step=n, key=f"w:{ds.name}:overview:start:{len(df)}")
        rows = df.iloc[int(start):int(start) + n]
    S.table(rows)

    st.subheader("Statistics")
    numeric, categorical = S.get_descriptions(df, ds.version)
    if len(numeric):
        st.dataframe(numeric.style.format(_number), width="stretch", height=min(500, 38 + 35 * len(numeric)))
    if len(categorical):
        st.dataframe(categorical, width="stretch", height=min(400, 38 + 35 * len(categorical)))

    st.subheader("One column")
    col = S.select("Column", df.columns, "overview:column", ds)
    _column(ds, df[col], o.kinds[col])


def _number(value: float) -> str:
    if pd.isna(value):
        return ""
    if float(value).is_integer() and abs(value) < 1e15:
        return f"{value:,.0f}"
    return f"{value:,.4f}" if 0.001 <= abs(value) < 1e6 else f"{value:.4g}"


def _column(ds: Dataset, s: pd.Series, kind: str) -> None:
    left, right = st.columns([3, 2])
    with left:
        name = str(s.name)
        if kind == profiling.NUMERIC:
            fig = plots.histogram(ds.current, name, clip=True)
        elif kind == profiling.DATETIME:
            from qde.temporal import counts_over_time

            fig = plots.rows_over_time(counts_over_time(s), name)
        else:
            fig = plots.bar(ds.current, name, top=15)
        S.chart(fig, "overview:column")
    with right:
        counts = profiling.value_counts(s).head(15)
        st.dataframe(pd.DataFrame({"value": [str(v) for v in counts.index], "rows": counts.to_numpy(),
                                   "share %": (100 * counts.to_numpy() / max(len(s), 1)).round(2)}),
                     width="stretch", hide_index=True, height=360)
