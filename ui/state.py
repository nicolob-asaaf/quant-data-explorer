"""Session state, caching and the small widgets shared by all sections."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import pandas as pd
import streamlit as st

from qde import cleaning, plots, profiling, quality, static, temporal
from qde.cleaning import Dataset
from qde.loading import LoadedTable
from qde.operations import FILTER_OPS, Condition, OperationError, OpResult, filter_rows
from qde.profiling import BOOLEAN, CATEGORICAL, safe_nunique

NONE = "(none)"
CACHE = {"show_spinner": False, "max_entries": 40}


# --------------------------------------------------------------------------- datasets
def datasets() -> dict[str, Dataset]:
    return st.session_state.setdefault("datasets", {})


def add_dataset(name: str, df: pd.DataFrame, notes: list[str] | None = None, activate: bool = True) -> Dataset:
    base, i = name.strip() or "dataset", 2
    name = base
    while name in datasets():
        name, i = f"{base} ({i})", i + 1
    ds = Dataset(name, df, notes or [])
    datasets()[name] = ds
    if activate:
        st.session_state["next_active"] = name
    return ds


def add_tables(tables: list[LoadedTable]) -> None:
    for i, t in enumerate(tables):
        add_dataset(t.name, t.df, t.notes, activate=i == 0).plain_load = t.plain


def flash(message: str) -> None:
    """Show a message after the next rerun."""
    st.session_state["flash"] = message


# --------------------------------------------------------------------------- cached analysis (keyed by dataset version)
@st.cache_data(**CACHE)
def get_overview(_df: pd.DataFrame, version: str) -> profiling.Overview:
    return profiling.overview(_df)


@st.cache_data(**CACHE)
def get_issues(_df: pd.DataFrame, version: str) -> list[quality.Issue]:
    """Every finding, one per column."""
    return quality.run_checks(_df)


@st.cache_data(**CACHE)
def get_descriptions(_df: pd.DataFrame, version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return profiling.describe_numeric(_df), profiling.describe_categorical(_df)


@st.cache_data(**CACHE)
def get_auto_plots(_df: pd.DataFrame, version: str) -> list[plots.AutoPlot]:
    return plots.auto_plots(_df)


@st.cache_data(**CACHE)
def get_time(_df: pd.DataFrame, version: str, time: str, entity: str | None) -> tuple[temporal.TimeReport, pd.DataFrame | None]:
    return temporal.analyze(_df, time, entity), temporal.coverage(_df, time, entity) if entity else None


@st.cache_data(**CACHE)
def get_missing_png(_df: pd.DataFrame, version: str, view: str) -> tuple[bytes | None, str]:
    fig, note = static.missing_figure(_df, view)
    return (static.to_png(fig) if fig is not None else None), note


@st.cache_data(**CACHE)
def get_uniques(_df: pd.DataFrame, version: str, column: str, limit: int = 500) -> list | None:
    """Distinct values for pick lists, or None when there are too many."""
    if safe_nunique(_df[column]) > limit:
        return None
    try:
        return sorted(_df[column].dropna().unique().tolist())
    except TypeError:
        return sorted(_df[column].dropna().unique().tolist(), key=str)


@st.cache_resource(show_spinner=False, max_entries=10)
def get_safe_steps(_df: pd.DataFrame, version: str) -> list[cleaning.Step]:
    return cleaning.plan_safe_steps(_df)


# --------------------------------------------------------------------------- text
def md(text: str) -> str:
    """Escape dollar signs outside code spans, which Streamlit would read as LaTeX."""
    parts = text.split("`")
    return "`".join(p.replace("$", "\\$") if i % 2 == 0 else p for i, p in enumerate(parts))


# --------------------------------------------------------------------------- widgets that remember their value
def keep_widget_state() -> None:
    """Streamlit forgets widgets that are not on screen. Re-assigning their keys keeps them."""
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith("w:"):
            st.session_state[key] = st.session_state[key]


def _key(key: str, ds: Dataset | None) -> str:
    return f"w:{ds.name if ds else ''}:{key}"


def select(label: str, options: Sequence, key: str, ds: Dataset | None = None, default: Any = None, optional: bool = False,
           where: Any = None, **kwargs: Any) -> Any:
    """Select box that survives changes to its options. ``optional`` adds an empty choice."""
    opts = ([NONE] if optional else []) + list(options)
    if not opts:
        (where or st).selectbox(label, ["(no suitable column)"], disabled=True, key=f"none:{key}")
        return None
    full = _key(key, ds)
    if st.session_state.get(full) not in opts:
        st.session_state[full] = default if default in opts else opts[0]
    value = (where or st).selectbox(label, opts, key=full, **kwargs)
    return None if value == NONE and optional else value


def multi(label: str, options: Sequence, key: str, ds: Dataset | None = None, default: Sequence = (), where: Any = None,
          **kwargs: Any) -> list:
    full, opts = _key(key, ds), list(options)
    current = st.session_state.get(full, list(default))
    st.session_state[full] = [v for v in current if v in opts]
    return (where or st).multiselect(label, opts, key=full, **kwargs)


def nav(label: str, options: list[str], key: str) -> str:
    """Horizontal navigation. Only the chosen part is computed, unlike st.tabs."""
    full = _key(key, None)
    if st.session_state.get(full) not in options:
        st.session_state[full] = st.session_state.get(f"last:{key}", options[0])
    choice = st.segmented_control(label, options, key=full, label_visibility="collapsed") or st.session_state.get(
        f"last:{key}", options[0])
    st.session_state[f"last:{key}"] = choice
    return choice


def date_format(df: pd.DataFrame) -> dict[str, Any]:
    """Column settings that hide the 00:00:00 of columns holding plain dates."""
    out = {}
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            v = df[col].dropna()
            if (v == v.dt.normalize()).all():
                out[col] = st.column_config.DateColumn(format="YYYY-MM-DD")
    return out


def table(df: pd.DataFrame, height: int | None = None, limit: int = 1_000, hide_index: bool = False, **kwargs: Any) -> Any:
    """Data frame limited to ``limit`` rows so the browser stays quick."""
    if len(df) > limit:
        st.caption(f"Showing the first {limit:,} of {len(df):,} rows.")
    if height is not None:
        kwargs["height"] = min(height, 40 + 35 * max(len(df), 1))
    shown = df.head(limit)
    return st.dataframe(shown, width="stretch", hide_index=hide_index, column_config=date_format(shown), **kwargs)


def chart(fig: Any, key: str, **kwargs: Any) -> Any:
    return st.plotly_chart(fig, width="stretch", theme=None, key=f"chart:{key}",
                           config={"scrollZoom": True, "displaylogo": False}, **kwargs)


# --------------------------------------------------------------------------- filters
def filter_builder(ds: Dataset, key: str) -> list[Condition]:
    """Up to eight conditions. Unfinished ones are skipped."""
    count_key = f"w:{ds.name}:{key}:count"
    count = st.session_state.setdefault(count_key, 0)
    conditions: list[Condition] = []
    df = ds.current
    for i in range(count):
        a, b, c = st.columns([3, 2, 5])
        column = select("Column", df.columns, f"{key}:col{i}", ds, where=a)
        listed = get_uniques(df, ds.version, column)
        kind = profiling.column_kind(df[column])
        discrete = listed is not None and kind in (CATEGORICAL, BOOLEAN)
        op = select("Condition", FILTER_OPS, f"{key}:op{i}:{discrete}", ds, "is one of" if discrete else "≥", where=b)
        value: Any = None
        value2: Any = None
        value_key = f"{key}:val{i}:{column}"
        if op in ("is one of", "is not one of") and listed is not None:
            value = multi("Values", listed, value_key + ":multi", ds, where=c)
        elif op == "between":
            d, e = c.columns(2)
            value = d.text_input("From", key=_key(value_key + ":from", ds))
            value2 = e.text_input("To", key=_key(value_key + ":to", ds))
        elif op not in ("is missing", "is not missing"):
            hint = "2024-01-31" if kind == "datetime" else "a, b, c" if "one of" in op else ""
            value = c.text_input("Value", key=_key(value_key, ds), placeholder=hint)
        ready = op in ("is missing", "is not missing") or (value not in (None, "", []) and (op != "between" or value2))
        if ready:
            conditions.append(Condition(column, op, value, value2))
    a, b, _ = st.columns([2, 2, 6])

    def bump(by: int) -> None:
        st.session_state[count_key] = min(8, max(0, st.session_state.get(count_key, 0) + by))

    a.button("Add filter", key=f"{key}:add", icon=":material/add:", on_click=bump, args=(1,), disabled=count >= 8)
    if count:
        b.button("Remove last", key=f"{key}:remove", on_click=bump, args=(-1,))
    return conditions


def filtered(ds: Dataset, conditions: list[Condition], match: str = "all") -> pd.DataFrame:
    """Current data after the filters; problems are shown and the filter ignored."""
    if not conditions:
        return ds.current
    try:
        return filter_rows(ds.current, conditions, match).df
    except OperationError as exc:
        st.warning(md(f"Filter not applied. {exc}"))
        return ds.current


# --------------------------------------------------------------------------- operation results
def change_summary(before: pd.DataFrame, after: pd.DataFrame) -> None:
    change = cleaning.compare_versions(before, after)
    facts = [f"{change.rows_before:,} → {change.rows_after:,} rows"]
    if change.cells:
        facts.append(f"{change.total_cells:,} cells changed")
    if change.added:
        facts.append("added " + ", ".join(f"`{c}`" for c in change.added[:5]))
    if change.removed:
        facts.append("removed " + ", ".join(f"`{c}`" for c in change.removed[:5]))
    if change.retyped:
        facts.append(", ".join(f"`{c}`: {t}" for c, t in list(change.retyped.items())[:4]))
    st.markdown(md(" · ".join(facts)))
    if len(change.examples):
        st.dataframe(change.examples, width="stretch", hide_index=True)


def run(fn: Callable[[], OpResult]) -> OpResult | None:
    """Run an operation and show a readable message when it cannot run."""
    try:
        return fn()
    except OperationError as exc:
        st.warning(md(str(exc)))
    except MemoryError:
        st.error("Not enough memory for this result. Filter or aggregate first.")
    return None


def result_panel(ds: Dataset | None, result: OpResult | None, key: str, new_name: str = "result", allow_apply: bool = True,
                 mode: str = "Manual", show_change: bool = True) -> None:
    """Preview of an operation with its pandas code, and buttons to apply it or keep it as a new dataset."""
    if result is None:
        return
    st.markdown(md(f"**Preview.** {result.message}"))
    if ds is not None and allow_apply and show_change:
        change_summary(ds.current, result.df)
    shown = result.df
    fresh = [c for c in result.columns if c in shown.columns]
    if allow_apply and show_change and fresh:
        context = [c for c in shown.columns if c not in fresh]
        shown = shown[fresh + context] if len(fresh) < len(shown.columns) else shown
    table(shown, height=300, limit=500)
    a, b, c = st.columns([2, 3, 2], vertical_alignment="bottom")
    if ds is not None and allow_apply:
        if a.button(f"Apply to {ds.name}", type="primary", key=f"{key}:apply"):
            entry = ds.apply(result, mode)
            flash(f"Step {entry.step}: {entry.action}")
            st.rerun()
    name = b.text_input("New dataset name", value=new_name, key=f"{key}:name")
    if c.button("Save as new dataset", key=f"{key}:save", type="secondary" if allow_apply else "primary"):
        origin = f"Created from {ds.name}: {result.message}" if ds else result.message
        made = add_dataset(name, result.df.reset_index(drop=True), [origin])
        flash(f"Saved as {made.name}. It is now the active dataset.")
        st.rerun()
    with st.expander("pandas code"):
        st.code(result.code, language="python")
