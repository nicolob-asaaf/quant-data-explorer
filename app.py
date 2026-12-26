"""Quantitative Data Explorer. Run with ``streamlit run app.py``."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import streamlit as st

from qde.loading import AUTO, LoadError, load_file
from ui import clean, explorer, overview, quality, visuals
from ui import state as S

matplotlib.use("Agg")  # the server has no window to draw in

SECTIONS = {
    "Overview": overview.render,
    "Data Quality": quality.render,
    "Data Explorer": explorer.render,
    "Visualizations": visuals.render,
    "Cleaning & Datasets": clean.render,
}
SAMPLES = Path(__file__).parent / "sample_data"
DELIMITERS = {"Detect": None, "Comma": ",", "Semicolon": ";", "Tab": "\t", "Pipe": "|", "Spaces": r"\s+"}
STYLE = """<style>
.block-container {padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1400px;}
[data-testid="stMetricValue"] {font-size: 1.45rem;}
h3 {padding-top: 1.2rem;}
</style>"""


def load(source: object, name: str) -> None:
    options = {"delimiter": DELIMITERS[st.session_state.get("w::load:delimiter", "Detect")],
               "header_row": {"Detect": AUTO, "None in the file": None}.get(
                   st.session_state.get("w::load:names", "Detect"), int(st.session_state.get("w::load:header", 1)) - 1)}
    try:
        with st.spinner(f"Loading {name}…"):
            S.add_tables(load_file(source, name, **options))  # type: ignore[arg-type]
    except LoadError as exc:
        st.error(S.md(f"{name}: {exc}"))


def load_all(files: list) -> None:
    """Load uploaded files and make the first one active."""
    known = set(S.datasets())
    for file in files:
        load(file, file.name)
    added = [name for name in S.datasets() if name not in known]
    if added:
        st.session_state["next_active"] = added[0]


def load_samples() -> None:
    for i, file in enumerate(("prices_dirty.csv", "reference.xlsx")):
        for t in load_file(SAMPLES / file):
            S.add_dataset(t.name, t.df, t.notes, activate=i == 0).plain_load = t.plain


def sidebar() -> None:
    with st.sidebar:
        st.markdown("### Data Explorer")
        files = st.file_uploader("Load files", accept_multiple_files=True, key="uploader",
                                 help="CSV and other text, Excel, Parquet, Feather or JSON, also zipped. Excel sheets become separate datasets.")
        seen = st.session_state.setdefault("seen_files", set())
        new = [f for f in files or [] if f.file_id not in seen]
        seen.update(f.file_id for f in new)
        load_all(new)
        with st.expander("Path and options"):
            st.selectbox("Separator", list(DELIMITERS), key="w::load:delimiter")
            if st.selectbox("Column names", ["Detect", "On line…", "None in the file"], key="w::load:names") == "On line…":
                st.number_input("Line number", 1, 1000, key="w::load:header")
            path = st.text_input("File path", placeholder="/data/trades.parquet", help="Faster than uploading a large file.", key="w::load:path")
            a, b = st.columns(2)
            if a.button("Load path", disabled=not path.strip()):
                load(path.strip().strip("'\""), Path(path.strip().strip("'\"")).name)
            if b.button("Reload files", disabled=not files, help="Read the files above again with these options."):
                load_all(files or [])

        names = list(S.datasets())
        if not names:
            return
        wanted = st.session_state.pop("next_active", None)
        if wanted in names:
            st.session_state["w::active"] = wanted
        active = S.select("Active dataset", names, "active")
        ds = S.datasets()[active]
        st.caption(f"{len(ds.current):,} rows × {ds.current.shape[1]} columns · {len(ds.log)} step{'s' if len(ds.log) != 1 else ''} applied")
        a, b = st.columns(2)
        if a.button("Undo", icon=":material/undo:", disabled=not ds.can_undo, width="stretch", help="Undo the last step"):
            entry = ds.undo()
            S.flash(f"Undone: {entry.action}" if entry else "Nothing to undo.")
            st.rerun()
        if b.button("Close", icon=":material/close:", width="stretch", help="Remove this dataset from the session"):
            del S.datasets()[active]
            st.rerun()


def main() -> None:
    st.set_page_config("Data Explorer", ":material/query_stats:", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    S.keep_widget_state()
    sidebar()
    if message := st.session_state.pop("flash", None):
        st.toast(S.md(message), icon=":material/check:")
    if not S.datasets():
        st.title("Load a dataset to begin")
        st.write("Add CSV, Excel or Parquet files in the sidebar, or try the sample: two years of daily prices with planted errors.")
        if st.button("Load sample data", type="primary"):
            load_samples()
            st.rerun()
        return
    ds = S.datasets()[st.session_state["w::active"]]
    section = S.nav("Section", list(SECTIONS), "section")
    st.header(ds.name, anchor=False)
    SECTIONS[section](ds)


main()
