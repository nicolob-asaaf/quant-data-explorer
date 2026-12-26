"""Section 5: safe, suggested and manual cleaning, combining datasets, log and export."""

from __future__ import annotations

import streamlit as st

from qde import cleaning, combine
from qde import operations as ops
from qde.cleaning import Dataset
from qde.loading import LoadError, to_csv_bytes, to_excel_bytes, to_parquet_bytes
from qde.profiling import NUMERIC, columns_of, find_entity_columns, find_time_columns
from qde.quality import group_labels

from . import state as S


def render(ds: Dataset) -> None:
    view = S.nav("Mode", ["Safe automatic", "Suggested", "Manual", "Combine datasets", "Log & export"], "clean:view")
    {"Safe automatic": _safe, "Suggested": _suggested, "Manual": _manual, "Combine datasets": _combine, "Log & export": _export}[view](ds)


# --------------------------------------------------------------------------- safe
def _safe(ds: Dataset) -> None:
    with st.spinner("Looking for safe steps…"):
        steps = S.get_safe_steps(ds.current, ds.version)
    if not steps:
        st.success("Nothing left that can be cleaned without a decision.")
        return
    st.caption("These steps have one sensible reading and keep all information. Untick any you do not want.")
    chosen = set()
    for step in steps:
        label = f"**{step.title}**" + (f" in `{step.column}`" if step.column else "") + f" · {step.count:,} · {step.detail}"
        if st.checkbox(S.md(label), value=True, key=f"safe:{ds.version}:{step.key}"):
            chosen.add(step.key)
    results = cleaning.run_safe_steps(ds.current, steps, chosen)
    if not results:
        return
    if st.button(f"Apply {len(results)} step{'s' if len(results) != 1 else ''}", type="primary", key="safe:apply"):
        for result in results:
            ds.apply(result, "Safe")
        S.flash(f"Applied {len(results)} safe step(s). Undo them one by one in the sidebar.")
        st.rerun()
    st.markdown("**Preview**")
    S.change_summary(ds.current, results[-1].df)
    S.table(results[-1].df, height=260, limit=200)


# --------------------------------------------------------------------------- suggested
def _suggested(ds: Dataset) -> None:
    df = ds.current
    with st.spinner("Checking the data…"):
        issues = S.get_issues(df, ds.version)
        safe = S.get_safe_steps(df, ds.version)
    if safe:
        st.info(f"{len(safe)} safe step(s) are waiting. Run those first: suggestions are more accurate afterwards.")
    times = find_time_columns(df)
    suggestions = cleaning.suggest(df, issues, group_labels(df, find_entity_columns(df)), times[0] if times else None)
    if not suggestions:
        st.success("No open suggestions.")
        return
    st.caption("Each of these needs a decision. Nothing changes until you apply a choice.")
    for n, item in enumerate(suggestions[:60]):
        with st.expander(S.md(item.title), expanded=n == 0):
            st.markdown(S.md(item.why))
            labels = [o.label for o in item.options]
            pick = st.radio("Choice", labels, index=item.default, key=f"sugg:{ds.version}:{n}", label_visibility="collapsed")
            option = item.options[labels.index(pick)]
            if len(item.rows) and st.toggle("Show affected rows", key=f"sugg:rows:{ds.version}:{n}"):
                S.table(df.iloc[item.rows], height=240, limit=300)
            if option.run is None:
                continue
            result = S.run(lambda o=option: o.run(df))
            if result is None:
                continue
            S.change_summary(df, result.df)
            if st.button("Apply", type="primary", key=f"sugg:apply:{n}"):
                entry = ds.apply(result, "Suggested")
                S.flash(f"Step {entry.step}: {entry.action}")
                st.rerun()
    if len(suggestions) > 60:
        st.caption(f"{len(suggestions) - 60} more appear once these are settled.")


# --------------------------------------------------------------------------- manual
def _manual(ds: Dataset) -> None:
    df = ds.current
    task = S.select("Task", ["Handle missing values", "Replace values", "Convert a type", "Rename columns", "Remove columns",
                             "Remove rows by condition", "Remove rows by number", "Remove duplicates", "Handle outliers", "Sort"],
                    "manual:task", ds)
    entities, times = find_entity_columns(df), find_time_columns(df)
    result = None
    if task == "Handle missing values":
        gaps = [c for c in df.columns if df[c].isna().any()]
        if not gaps:
            st.success("No missing values.")
            return
        a, b = st.columns([3, 2])
        cols = S.multi("Columns with missing values", gaps, "miss:cols", ds, gaps[:1], where=a)
        how = S.select("Method", ["remove rows", *ops.FILL_METHODS], "miss:how", ds, where=b)
        if not cols:
            return
        if how == "remove rows":
            rule = S.select("Remove a row when", ["any of them is missing", "all of them are missing"], "miss:rule", ds)
            result = S.run(lambda: ops.drop_missing(df, cols, rule.split()[0]))
        else:
            value = by = order = None
            c, d = st.columns(2)
            if how == "fixed value":
                value = c.text_input("Fill with", key=f"w:{ds.name}:miss:value")
            elif how != "most common":
                by = S.select("Within each", [x for x in df.columns if x not in cols], "miss:by", ds, entities[0] if entities else None, optional=True, where=c)
                if how not in ("median", "mean"):
                    order = S.select("Ordered by", [x for x in df.columns if x not in cols and x != by], "miss:order", ds, times[0] if times else None,
                                     optional=True, where=d)
            if how in ("backward fill", "interpolate"):
                st.warning("This uses later observations to fill earlier ones. In a time series that leaks the future.")
            if how == "fixed value" and not value:
                return
            result = S.run(lambda: ops.fill_missing(df, cols, how, value, by, order))
    elif task == "Replace values":
        a, b, c = st.columns(3)
        col = S.select("Column", df.columns, "repl:col", ds, where=a)
        known = S.get_uniques(df, ds.version, col, 200)
        old = S.select("Replace", known, f"repl:old:{col}", ds, where=b) if known else b.text_input("Replace", key=f"w:{ds.name}:repl:old")
        new = c.text_input("With (empty = missing)", key=f"w:{ds.name}:repl:new")
        if old is not None and old != "":
            result = S.run(lambda: ops.replace_values(df, col, {old: new if new != "" else None}))
    elif task == "Convert a type":
        a, b, c = st.columns(3)
        col = S.select("Column", df.columns, "conv:col", ds, where=a)
        to = S.select("To", ops.CONVERT_TO, "conv:to", ds, where=b)
        first = None
        if to == "datetime":
            order = S.select("Day or month first?", ["Detect", "Day first", "Month first"], "conv:order", ds, where=c)
            first = {"Detect": None, "Day first": True, "Month first": False}[order]
        result = S.run(lambda: ops.convert_type(df, col, to, first))
    elif task == "Rename columns":
        a, b = st.columns(2)
        col = S.select("Column", df.columns, "ren:col", ds, where=a)
        new = b.text_input("New name", key=f"w:{ds.name}:ren:new")
        if new.strip() and new.strip() != col:
            result = S.run(lambda: ops.rename_columns(df, {col: new}))
    elif task == "Remove columns":
        cols = S.multi("Columns", df.columns, "drop:cols", ds)
        if cols:
            result = S.run(lambda: ops.drop_columns(df, cols))
    elif task == "Remove rows by condition":
        st.caption("Rows that match are removed.")
        conditions = S.filter_builder(ds, "remove")
        if conditions:
            match = S.select("Rows must match", ["all", "any"], "remove:match", ds) if len(conditions) > 1 else "all"
            result = S.run(lambda: ops.filter_rows(df, conditions, match, drop=True))
    elif task == "Remove rows by number":
        text = st.text_input("Row numbers", key=f"w:{ds.name}:rows", placeholder="17, 204, 300-310",
                             help="The numbers shown on the left of every table.")
        if text.strip():
            labels = _row_numbers(text)
            if labels is None:
                st.warning("Use whole numbers and ranges, such as 17, 204, 300-310.")
            else:
                result = S.run(lambda: ops.drop_rows(df, labels))
    elif task == "Remove duplicates":
        a, b = st.columns([3, 1])
        cols = S.multi("Compare on (empty = all columns)", df.columns, "dup:cols", ds, where=a)
        keep = S.select("Keep", ["first", "last"], "dup:keep", ds, where=b)
        result = S.run(lambda: ops.drop_duplicates(df, cols or None, keep))
    elif task == "Handle outliers":
        a, b, c, d = st.columns(4)
        col = S.select("Column", columns_of(df, NUMERIC), "out:col", ds, where=a)
        by = S.select("Within each", [x for x in df.columns if x != col], "out:by", ds, entities[0] if entities else None, optional=True, where=b)
        action = S.select("Action", ["flag", "set missing", "cap"], "out:action", ds, where=c)
        k = d.slider("Fence (× IQR)", 1.5, 10.0, 3.0, 0.5, key=f"w:{ds.name}:out:k")
        if col:
            result = S.run(lambda: ops.handle_outliers(df, col, action, by, k))
    else:
        a, b = st.columns([3, 1])
        cols = S.multi("Sort by", df.columns, "sort:cols", ds, (entities[:1] + times[:1]), where=a)
        up = S.select("Order", ["Ascending", "Descending"], "sort:order", ds, where=b) == "Ascending"
        if cols:
            result = S.run(lambda: ops.sort_rows(df, cols, up))
    S.result_panel(ds, result, "manual", f"{ds.name} cleaned")


def _row_numbers(text: str) -> list[int] | None:
    out: list[int] = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                lo, hi = (int(x) for x in part.split("-"))
                if hi - lo > 1_000_000 or hi < lo:
                    return None
                out.extend(range(lo, hi + 1))
            else:
                out.append(int(part))
        except ValueError:
            return None
    return out


# --------------------------------------------------------------------------- combine
def _combine(ds: Dataset) -> None:
    every = S.datasets()
    if len(every) < 2:
        st.info("Load a second dataset in the sidebar to compare or combine.")
        return
    how = S.nav("Task", ["Merge", "Compare schemas", "Compare values", "Concatenate"], "combine:how")
    names = list(every)
    if how == "Merge":
        _merge(ds, every)
    elif how == "Compare schemas":
        chosen = S.multi("Datasets", names, "schema:names", None, names[:4])
        if len(chosen) < 2:
            st.info("Choose at least two datasets.")
            return
        tables = {n: every[n].current for n in chosen}
        shared = combine.common_columns(tables)
        st.markdown(S.md("**Common columns:** " + (", ".join(f"`{c}`" for c in shared) if shared else "none with the same name")))
        S.table(combine.schema_comparison(tables), hide_index=True)
        ranges = combine.date_ranges(tables)
        if len(ranges):
            st.markdown("**Date ranges**")
            S.table(ranges, hide_index=True)
            window = combine.shared_window(ranges)
            if window:
                st.caption(f"All overlap from {window[0]} to {window[1]}.")
            elif ranges["dataset"].nunique() > 1:
                st.warning("The main date columns do not overlap.")
    elif how == "Compare values":
        other = S.select("Compare with", [n for n in names if n != ds.name], "diff:other", ds)
        shared = combine.common_columns({ds.name: ds.current, other: every[other].current})
        if not shared:
            st.info("The two datasets have no column in common.")
            return
        guess = [c for c in (find_entity_columns(ds.current)[:1] + find_time_columns(ds.current)[:1]) if c in shared]
        key = S.multi("Key that identifies a row", shared, "diff:key", ds, guess or shared[:1])
        if not key:
            return
        try:
            diff = combine.compare_datasets(ds.current, every[other].current, key)
        except ops.OperationError as exc:
            st.warning(S.md(str(exc)))
            return
        c = st.columns(4)
        c[0].metric("Matched rows", f"{diff.compared:,}")
        c[1].metric(f"Only in {ds.name}", f"{len(diff.only_left):,}")
        c[2].metric(f"Only in {other}", f"{len(diff.only_right):,}")
        c[3].metric("Different values", f"{int(diff.by_column['different values'].sum()) if len(diff.by_column) else 0:,}")
        S.table(diff.by_column, hide_index=True)
        if len(diff.changes):
            st.markdown(S.md(f"**Differences** (first = {ds.name}, second = {other})"))
            S.table(diff.changes, height=300, hide_index=True)
        if len(diff.only_left):
            with st.expander(f"Rows only in {ds.name}"):
                S.table(diff.only_left)
        if len(diff.only_right):
            with st.expander(f"Rows only in {other}"):
                S.table(diff.only_right)
    else:
        chosen = S.multi("Datasets, in order", names, "concat:names", None, names[:2])
        a, b = st.columns(2)
        source = a.toggle("Add a column with the dataset name", value=True, key="concat:source")
        only = b.toggle("Keep only common columns", key="concat:common")
        if len(chosen) < 2:
            st.info("Choose at least two datasets.")
            return
        result = S.run(lambda: combine.concat({n: every[n].current for n in chosen}, source, only))
        S.result_panel(None, result, "concat", "stacked", allow_apply=False)


def _merge(ds: Dataset, every: dict[str, Dataset]) -> None:
    left = ds.current
    a, b = st.columns(2)
    a.text_input("Left", ds.name, disabled=True, help="The active dataset. Change it in the sidebar.", key=f"merge:left:{ds.name}")
    other = S.select("Right", [n for n in every if n != ds.name], "merge:right", ds, where=b)
    right = every[other].current
    pair = f"{ds.name}|{other}"
    candidates = combine.join_key_candidates(left, right)
    best_left: list[str] = []
    best_right: list[str] = []
    if len(candidates):
        with st.expander("Possible join keys", expanded=True):
            st.dataframe(candidates, width="stretch", hide_index=True)
        usable = candidates[candidates["left values matched %"] > 0]
        for _, row in usable.iterrows():
            same = str(row["left column"]).lower() == str(row["right column"]).lower()
            if (not best_left or same) and row["left column"] not in best_left and row["right column"] not in best_right:
                best_left.append(row["left column"])
                best_right.append(row["right column"])
            if len(best_left) == 2 or (len(best_left) == 1 and (row["unique in left"] or row["unique in right"])):
                break
    else:
        st.caption("No obvious join key found. Choose the columns by hand.")
    a, b, c = st.columns([3, 3, 2])
    left_on = S.multi("Left key", left.columns, f"merge:lon:{pair}", ds, best_left, where=a)
    right_on = S.multi("Right key", right.columns, f"merge:ron:{pair}", ds, best_right, where=b)
    how = S.select("Join", combine.HOW, "merge:how", ds, where=c)
    if not left_on or len(left_on) != len(right_on):
        st.info("Choose the same number of key columns on both sides, in matching order.")
        return
    try:
        check = combine.check_merge(left, right, left_on, right_on)
    except ops.OperationError as exc:
        st.warning(S.md(str(exc)))
        return
    if check.blocking:
        st.error(S.md(check.warnings[0]))
        return
    c = st.columns(4)
    c[0].metric("Relation", check.relation)
    c[1].metric("Rows after the join", f"{check.rows[how]:,}", f"{check.rows[how] - len(left):+,} vs left", delta_color="off")
    c[2].metric("Left rows without match", f"{check.left_unmatched:,}")
    c[3].metric("Right rows without match", f"{check.right_unmatched:,}")
    severe = check.relation == "many-to-many"
    for text in check.warnings:
        (st.error if severe and text.startswith("Many-to-many") else st.warning)(S.md(text))
    if not check.warnings:
        st.success("Keys match and the join adds no unexpected rows.")
    for title, frame in (("Left keys without match", check.left_only), ("Right keys without match", check.right_only),
                         ("Keys that repeat on the right", check.duplicates)):
        if len(frame):
            with st.expander(f"{title} ({len(frame):,}{'+' if len(frame) == 200 else ''})"):
                S.table(frame, hide_index=True)
    if severe and not st.checkbox("I understand that rows will be multiplied", key=f"merge:sure:{pair}"):
        return
    source = st.toggle("Add a column showing where each row came from", key="w::merge:indicator")
    result = S.run(lambda: combine.merge(left, right, left_on, right_on, how, source))
    S.result_panel(None, result, "merge", f"{ds.name} + {other}", allow_apply=False)


# --------------------------------------------------------------------------- log and export
def _export(ds: Dataset) -> None:
    df = ds.current
    st.subheader("Cleaning log")
    if ds.log:
        log = ds.log_table()
        st.dataframe(log.drop(columns=["code", "plain"]), width="stretch", hide_index=True)
        st.caption(f"Original: {len(ds.original):,} rows × {ds.original.shape[1]} columns. Now: {len(df):,} × {df.shape[1]}. "
                   "The original is kept unchanged.")
        a, b, c = st.columns(3)
        a.download_button("Log (CSV)", to_csv_bytes(log), f"{ds.name}_log.csv", "text/csv", icon=":material/download:")
        b.download_button("Steps as Python script", ds.script().encode(), f"{ds.name}_cleaning.py", "text/x-python", icon=":material/code:")
        b.download_button("The same in plain pandas", ds.plain_script().encode(), f"{ds.name}_plain.py", "text/x-python", icon=":material/code:")
        with c.popover("Reset to original"):
            st.write("This removes every step. It cannot be undone.")
            if st.button("Reset", type="primary", key="export:reset"):
                ds.reset()
                S.flash("Back to the original data.")
                st.rerun()
    else:
        st.caption("No steps yet. The data is as loaded.")
    st.subheader("Export")
    a, b = st.columns(2, vertical_alignment="bottom")
    kind = S.select("Format", ["CSV", "Parquet", "Excel"], "export:kind", ds, where=a)
    if b.button("Prepare file", type="primary", key="export:prepare"):
        maker, suffix, mime = {"CSV": (to_csv_bytes, "csv", "text/csv"), "Parquet": (to_parquet_bytes, "parquet", "application/octet-stream"),
                               "Excel": (to_excel_bytes, "xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}[kind]
        try:
            with st.spinner("Writing…"):
                st.session_state["export"] = (ds.version, kind, maker(df), f"{ds.name}_cleaned.{suffix}", mime)
        except (LoadError, ValueError, TypeError) as exc:
            st.error(S.md(f"Could not write the file: {exc}"))
    ready = st.session_state.get("export")
    if ready and ready[:2] == (ds.version, kind):
        st.download_button(f"Download {ready[3]} ({len(ready[2]) / 1e6:,.1f} MB)", ready[2], ready[3], ready[4], icon=":material/download:")
