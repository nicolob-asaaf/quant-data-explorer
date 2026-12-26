"""The import interface."""

import pandas as pd
import pytest

import qde

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
PRICES, REFERENCE = ROOT / "sample_data" / "prices_dirty.csv", ROOT / "sample_data" / "reference.xlsx"


@pytest.fixture()
def d():
    return qde.load(PRICES)


def test_look(d, capsys):
    assert len(d.overview()) == 12 and "ticker + date" in capsys.readouterr().out
    issues = d.issues()
    assert len(d.issues("volume")) < len(issues)
    number = issues.index[(issues["columns"] == "high, low")][0]
    assert len(d.rows(number)) == 4 and len(d.rows(number, context=1)) > 4
    assert all(isinstance(d.rows(i), pd.DataFrame) for i in issues.index)
    assert d.time().frequency == "business daily" and len(d.gaps()) == 1 and len(d.coverage()) == 8
    assert len(d.describe()) == 6 and "ticker" in d.describe_categories().index and "sales" not in d._repr_html_()


def test_changes_chain_undo_and_script(d, tmp_path):
    d.clean().replace("volume", {-999: None}).remove("volume < 0").drop("close_copy").filter("close > 0 and close < 10 * open")
    d.fill("volume", "median", by="ticker").create("range", "(high - low) / close").sort(["ticker", "date"])
    assert (d.df["volume"] > 0).all() and len(d.log) == 12
    scope: dict = {}
    exec(d.script(tmp_path / "s.py").replace('df.to_csv("cleaned.csv", index=False)', ""), scope)
    pd.testing.assert_frame_equal(scope["df"], d.df)
    d.undo()
    assert len(d.log) == 11
    d.reset()
    pd.testing.assert_frame_equal(d.df, d.original)


def test_your_dataframe_is_never_touched():
    mine = pd.DataFrame({"x": [1.0, None, 3.0]}, index=pd.date_range("2024-01-01", periods=3, name="date"))
    before = mine.copy(deep=True)
    d = qde.explore(mine, quiet=True)
    assert d.columns == ["date", "x"]  # a date index becomes a column
    d.fill("x", value=0)
    handed, column = d.df, d["x"]
    handed.loc[0, "x"] = 99  # changing what you were handed does not leak back either
    column.iloc[0] = 99
    assert d.df["x"].tolist() == [1, 0, 3]
    pd.testing.assert_frame_equal(mine, before)


def test_every_plot(d):
    d.clean()
    for args in [("close",), ("side",), ("date",), ("date", "close"), ("open", "close")]:
        assert d.plot(*args).data
    for kind in ("hist", "density", "box"):
        assert d.plot("close", kind=kind, color="ticker").data
    assert d.plot("ticker", "close", kind="bar").data and d.plot("open", "close", kind="heatmap").data
    assert len(d.plot("date", "close", color="ticker", where='ticker in ["ALFA", "GOLF"]').data) == 2
    assert d.charts(show=False) and d.correlation().data
    for view in ("matrix", "bar", "heatmap", "dendrogram"):
        assert d.missing(view) is not None


def test_combine(d):
    ref = qde.load(REFERENCE)
    assert qde.check_merge(d, ref, left_on="ticker", right_on="symbol").relation == "many-to-many"
    with pytest.raises(qde.OperationError, match="Many-to-many"):
        d.merge(ref, left_on="ticker", right_on="symbol")
    assert len(d.merge(ref, left_on="ticker", right_on="symbol", allow_many_to_many=True)) > len(d)
    ref.drop_duplicates("symbol")
    assert len(d.merge(ref, left_on="ticker", right_on="symbol")) == len(d)
    with pytest.raises(qde.OperationError, match="ticker = symbol"):
        d.merge(ref)
    assert len(qde.concat({"a": d, "b": d.df})) == 2 * len(d) and len(qde.schemas({"a": d, "b": ref})) == 16
    assert len(d.group("ticker", "close", ["mean", "std"])) == 8 and "ALFA" in d.pivot("date", "ticker", "close")


def test_save_and_sheets(d, tmp_path):
    for name in ("o.csv", "o.parquet", "o.xlsx"):
        assert len(qde.load(d.save(tmp_path / name))) == len(d)
    with pd.ExcelWriter(tmp_path / "two.xlsx") as w:
        pd.DataFrame({"a": [1]}).to_excel(w, sheet_name="one", index=False)
        pd.DataFrame({"b": [2]}).to_excel(w, sheet_name="two", index=False)
    assert qde.load(tmp_path / "two.xlsx").columns == ["a"]
    second = qde.load(tmp_path / "two.xlsx", sheet="two")
    assert second.columns == ["b"] and "[1].df" in second.script()


def test_messages_for_mistakes(d, tmp_path):
    for call in (lambda: d.plot("nope"), lambda: d.plot("notional", kind="hist"), lambda: d.rows(999), lambda: d.missing("pie"),
                 lambda: d.filter("nope > 1"), lambda: d.save("x.json"), lambda: d.group("ticker", "close", period="M")):
        with pytest.raises(qde.OperationError):
            call()
    with pytest.raises(qde.LoadError):
        qde.load(tmp_path / "ghost.csv")
    with pytest.raises(qde.LoadError):
        qde.load(REFERENCE, sheet="ghost")
    with pytest.raises(TypeError):
        qde.explore("file.csv")
