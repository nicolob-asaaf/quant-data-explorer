"""Section 2: what is wrong, what is unusual, and what to do about it."""

from __future__ import annotations

import numpy as np
import streamlit as st

from qde.cleaning import Dataset
from qde.fixes import attach
from qde.loading import to_csv_bytes
from qde.quality import ERROR, INFO, REVIEW, Issue, issues_table, summarize, why

from . import state as S

HELP = {
    ERROR: "Almost certainly wrong.",
    REVIEW: "Could be wrong, could be real. You decide.",
    INFO: "Valid, but worth knowing.",
}
ICONS = {ERROR: ":material/error:", REVIEW: ":material/help:", INFO: ":material/info:"}


def render(ds: Dataset) -> None:
    df = ds.current
    with st.spinner("Checking the data…"):
        issues = attach(summarize(S.get_issues(df, ds.version)), df)
    cells = st.columns(3)
    for cell, verdict in zip(cells, (ERROR, REVIEW, INFO)):
        cell.metric(f"{ICONS[verdict]} {verdict}", sum(i.severity == verdict for i in issues), help=HELP[verdict])
    if not issues:
        st.success("No problems found by the automatic checks. Rules specific to this data still need your own judgement.")
        return

    options = [v for v in (ERROR, REVIEW, INFO) if any(i.severity == v for i in issues)]
    chosen = st.pills("Show", options, selection_mode="multi", key="w::quality:show", label_visibility="collapsed")
    shown = [i for i in issues if not chosen or i.severity in chosen]
    if not shown:
        shown = issues
    overview = issues_table(shown, len(df))
    st.caption("Select a row to inspect the observations behind it.")
    event = st.dataframe(
        overview[["priority", "verdict", "problem", "columns", "observations", "% of rows", "examples", "recommended treatment"]],
        width="stretch", hide_index=True, height=min(520, 38 + 35 * len(overview)), on_select="rerun",
        selection_mode="single-row", key=f"quality:table:{ds.version}:{'-'.join(chosen or [])}",
        column_config={"examples": st.column_config.TextColumn(width="medium"),
                       "recommended treatment": st.column_config.TextColumn(width="large")})
    picked = event.selection.rows if event else []
    _detail(ds, shown[picked[0]] if picked and picked[0] < len(shown) else shown[0])
    st.download_button("Download findings (CSV)", to_csv_bytes(issues_table(issues, len(df))), f"{ds.name}_quality.csv",
                       "text/csv", icon=":material/download:")


def _detail(ds: Dataset, issue: Issue) -> None:
    df = ds.current
    with st.container(border=True):
        names = ", ".join(f"`{c}`" for c in issue.columns[:6]) + (" …" if len(issue.columns) > 6 else "")
        st.markdown(S.md(f"#### {issue.label}{': ' + names if names else ''}"))
        st.markdown(f"{ICONS[issue.severity]} **{issue.severity}.** {S.md(issue.message)}")
        st.markdown(S.md(f"**What to do.** {issue.treatment}"))
        st.markdown(S.md(f"**Why it matters.** {why(issue)}"))
        if issue.code:
            st.code(issue.code, language="python")
        if issue.examples:
            st.markdown(S.md(f"**Examples.** {issue.examples}"))
        if issue.details is not None:
            S.table(issue.details, height=300, hide_index=True)
        if len(issue.rows):
            rows = issue.rows
            context = False
            if len(rows) <= 200:
                context = st.toggle("Show the two rows before and after each", key="w::quality:context",
                                    help="Tells a real move from a one-off spike.")
            if context:
                rows = np.unique(np.clip(np.concatenate([rows + d for d in range(-2, 3)]), 0, len(df) - 1))
            first = [c for c in issue.columns if c in df.columns] if len(issue.columns) < df.shape[1] else []
            view = df.iloc[rows[:500]]
            view = view[[c for c in df.columns if c not in first][:3] + first + [c for c in df.columns if c not in first][3:]]
            if issue.check == "Duplicate rows":
                view = view.sort_values(list(view.columns[:3]), key=lambda s: s.astype(str))
            if context:
                affected = set(df.index[issue.rows])
                view = view.copy()
                view.insert(0, "affected", ["●" if i in affected else "" for i in view.index])
            total = f" of {issue.count:,}" if issue.count > 500 and not context else ""
            st.caption(f"{min(len(rows), 500):,}{total} rows. The left-hand number is the row number in the original file.")
            S.table(view, height=380)
        st.caption("Fix it under Cleaning & Datasets.")

