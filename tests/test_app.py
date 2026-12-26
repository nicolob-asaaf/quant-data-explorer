"""Drives the real Streamlit app headlessly through every section and tool."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
SECTION, WAIT = "w::section", 120


@pytest.fixture()
def app(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=WAIT).run()
    ok(at)
    next(b for b in at.button if b.label == "Load sample data").click().run()
    return ok(at)


def ok(at: AppTest) -> AppTest:
    assert not at.exception, [e.value for e in at.exception]
    return at


def go(at: AppTest, key: str, value: str) -> AppTest:
    at.session_state[key] = value
    return ok(at.run())


def click(at: AppTest, label: str) -> AppTest:
    next(b for b in at.button if b.label.startswith(label)).click().run()
    return ok(at)


def current(at: AppTest, name: str = "prices_dirty"):
    return at.session_state["datasets"][name]


VIEWS = {
    "Overview": ("w::overview:rows", ["First", "Last", "Random", "From row…"]),
    "Data Quality": (None, []),
    "Data Explorer": ("w::explorer:view", ["Browse & filter", "Group & aggregate", "Pivot & reshape", "Columns", "Time"]),
    "Visualizations": ("w::visuals:view", ["Suggested charts", "Plot builder", "Correlation & pairs", "Missing values"]),
    "Cleaning & Datasets": ("w::clean:view", ["Safe automatic", "Suggested", "Manual", "Combine datasets", "Log & export"]),
}


@pytest.mark.parametrize("section", VIEWS)
def test_every_view_renders(app: AppTest, section: str) -> None:
    go(app, SECTION, section)
    key, views = VIEWS[section]
    for view in views:
        go(app, key, view)


def test_every_plot_type(app: AppTest) -> None:
    from qde.plots import PLOT_TYPES

    go(app, SECTION, "Visualizations")
    go(app, "w::visuals:view", "Plot builder")
    for kind in PLOT_TYPES:
        go(app, "w:prices_dirty:builder:kind", kind)
    go(app, "w::visuals:view", "Missing values")
    for view in ("Matrix", "Bar", "Heatmap", "Dendrogram"):
        go(app, "w::visuals:missingno", view)


def test_every_manual_task(app: AppTest) -> None:
    go(app, SECTION, "Cleaning & Datasets")
    go(app, "w::clean:view", "Manual")
    box = next(s for s in app.selectbox if s.label == "Task")
    for task in box.options:
        go(app, "w:prices_dirty:manual:task", task)


def test_safe_cleaning_undo_and_original(app: AppTest) -> None:
    before = current(app).original.copy()
    go(app, SECTION, "Cleaning & Datasets")
    click(app, "Apply")
    ds = current(app)
    assert len(ds.log) >= 4 and str(ds.current["date"].dtype).startswith("datetime64")
    assert ds.original.equals(before)
    steps = len(ds.log)
    click(app, "Undo")
    assert len(current(app).log) == steps - 1
    for section in VIEWS:  # everything still works on cleaned data
        go(app, SECTION, section)


def test_suggestion_and_export(app: AppTest) -> None:
    go(app, SECTION, "Cleaning & Datasets")
    click(app, "Apply")
    go(app, "w::clean:view", "Suggested")
    click(app, "Apply")  # first suggestion defaults to marking -999 as missing
    assert (current(app).current["volume"] == -999).sum() == 0
    go(app, "w::clean:view", "Log & export")
    for kind in ("CSV", "Parquet", "Excel"):
        go(app, "w:prices_dirty:export:kind", kind)
        click(app, "Prepare file")
        assert len(app.session_state["export"][2]) > 1000


def test_merge_creates_new_dataset(app: AppTest) -> None:
    go(app, SECTION, "Cleaning & Datasets")
    go(app, "w::clean:view", "Combine datasets")
    for how in ("Compare schemas", "Compare values", "Concatenate", "Merge"):
        go(app, "w::combine:how", how)
    assert any(m.value == "many-to-many" for m in app.metric)  # GOLF is listed twice in the reference table
    next(c for c in app.checkbox if "multiplied" in c.label).check().run()
    click(app, "Save as new dataset")
    merged = current(app, "prices_dirty + reference").current
    assert "sector" in merged and len(merged) > len(current(app).current)


def test_filter_builder(app: AppTest) -> None:
    go(app, SECTION, "Data Explorer")
    click(app, "Add filter")
    go(app, "w:prices_dirty:browse:col0", "ticker")
    next(m for m in app.multiselect if m.label == "Values").set_value(["ALFA"]).run()
    ok(app)
    click(app, "Apply to")
    assert set(current(app).current["ticker"]) == {"ALFA"}
