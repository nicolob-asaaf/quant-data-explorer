import numpy as np
import pandas as pd
import pytest

from qde import cleaning, combine
from qde import operations as ops
from qde.operations import Condition as C
from qde.operations import OperationError
from qde.quality import run_checks


@pytest.fixture()
def df():
    return pd.DataFrame({"t": ["b", "a", "a", "b"], "d": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-01", "2024-01-01"]),
                         "x": [4.0, np.nan, 1.0, 2.0], "n": [1, 2, 3, 4]})


def replay(result, df):
    """Run the generated code and check that it gives the same data."""
    from qde.parsing import as_datetime, parse_boolean, parse_numeric, time_key
    from qde.quality import outlier_bounds

    scope = dict(df=df.copy(), pd=pd, np=np, as_datetime=as_datetime, parse_boolean=parse_boolean, parse_numeric=parse_numeric,
                 outlier_bounds=outlier_bounds, time_key=time_key)
    exec(result.code, scope)
    pd.testing.assert_frame_equal(scope["df"], result.df)


@pytest.mark.parametrize("call", [
    lambda d: ops.filter_rows(d, [C("x", ">", "1"), C("t", "is one of", ["a", "b"])]),
    lambda d: ops.filter_rows(d, [C("d", "between", "2024-01-01", "2024-01-01")]),
    lambda d: ops.filter_rows(d, [C("x", "is missing"), C("t", "contains", "B")], "any", drop=True),
    lambda d: ops.filter_rows(d, [C("x", "≠", "4")]),
    lambda d: ops.query(d, 'x > 1 and t == "b"'),
    lambda d: ops.select_columns(d, ["n", "t"]),
    lambda d: ops.drop_columns(d, ["n"]),
    lambda d: ops.rename_columns(d, {"n": "count"}),
    lambda d: ops.sort_rows(d, ["t", "d"], False),
    lambda d: ops.create_column(d, "y", "x / n + 1"),
    lambda d: ops.transform(d, "n", "difference from previous", by="t", order="d"),
    lambda d: ops.transform(d, "x", "% change from previous", by="t", order="d"),
    lambda d: ops.transform(d, "x", "natural log"),
    lambda d: ops.transform(d, "d", "weekday"),
    lambda d: ops.convert_type(d, "n", "text"),
    lambda d: ops.convert_type(d, "x", "integer"),
    lambda d: ops.replace_values(d, "t", {"a": "z", "b": None}),
    lambda d: ops.fill_missing(d, ["x"], "forward fill", by="t", order="d"),
    lambda d: ops.fill_missing(d, ["x"], "median", by="t"),
    lambda d: ops.fill_missing(d, ["x"], "interpolate", by="t", order="d"),
    lambda d: ops.fill_missing(d, ["x"], "fixed value", "0"),
    lambda d: ops.fill_missing(d, ["x"], "most common"),
    lambda d: ops.drop_missing(d, ["x"]),
    lambda d: ops.drop_duplicates(d, ["t"], "last"),
    lambda d: ops.drop_rows(d, [0, 2]),
    lambda d: ops.handle_outliers(d, "n", "flag"),
    lambda d: ops.handle_outliers(d, "n", "cap", k=0.1),
    lambda d: ops.group_aggregate(d, ["t"], ["x", "n"], ["mean", "count"]),
    lambda d: ops.group_aggregate(d, ["d"], ["n"], ["sum"], period="M", time_col="d"),
    lambda d: ops.pivot(d, ["d"], "t", "n", "sum"),
    lambda d: ops.unpivot(d, ["t"], ["x", "n"]),
])
def test_operations_leave_input_alone_and_code_reproduces_them(df, call):
    before = df.copy(deep=True)
    result = call(df)
    pd.testing.assert_frame_equal(df, before)
    replay(result, df)


def test_transforms_respect_group_and_time(df):
    out = ops.transform(df, "n", "difference from previous", by="t", order="d").df
    assert out["n_diff"].tolist()[:2] == [-3, -1] and out["n_diff"].isna().tolist() == [False, False, True, True]
    text = df.assign(d=["02/12/2023", "31/01/2024", "15/02/2023", "01/03/2024"])  # alphabetical order would be wrong
    out = ops.transform(text, "n", "previous value", order="d").df
    assert out["n_prev"].tolist()[0] == 3 and np.isnan(out["n_prev"][2])


@pytest.mark.parametrize("call", [
    lambda d: ops.filter_rows(d, [C("x", ">", "abc")]), lambda d: ops.query(d, "nope > 1"), lambda d: ops.query(d, "x +"),
    lambda d: ops.create_column(d, "y", "x / missing"), lambda d: ops.drop_columns(d, list(d.columns)),
    lambda d: ops.rename_columns(d, {"x": "n"}), lambda d: ops.fill_missing(d, ["t"], "mean"),
    lambda d: ops.convert_type(d, "t", "datetime"), lambda d: ops.convert_type(d, "t", "boolean"),
    lambda d: ops.group_aggregate(d, ["d"], ["t"], ["mean"]), lambda d: ops.pivot(d, ["t"], "t", "x"),
    lambda d: ops.select_columns(d, ["ghost"]),
])
def test_bad_input_gives_a_readable_error(df, call):
    with pytest.raises(OperationError):
        call(df)


# ------------------------------------------------------------------ cleaning
def test_safe_cleaning_is_logged_reversible_and_reproducible(dirty, tmp_path):
    ds = cleaning.Dataset("p", dirty)
    snapshot = dirty.copy(deep=True)
    steps = cleaning.plan_safe_steps(ds.current)
    for r in cleaning.run_safe_steps(ds.current, steps):
        ds.apply(r, "Safe")
    assert set(ds.current["side"].unique()) == {"Buy", "Sell"} and len(ds.current) == 4057
    assert pd.api.types.is_datetime64_any_dtype(ds.current["date"]) and pd.api.types.is_numeric_dtype(ds.current["notional"])
    assert cleaning.plan_safe_steps(ds.current) == []
    assert ds.current["close"].isna().sum() == dirty.loc[ds.current.index, "close"].isna().sum()  # nothing invented

    source = tmp_path / "in.csv"
    dirty.to_csv(source, index=False)
    scope: dict = {}
    exec(ds.script(source.as_posix()).replace('df.to_csv("cleaned.csv", index=False)', ""), scope)
    pd.testing.assert_frame_equal(scope["df"], ds.current)

    while ds.can_undo:
        ds.undo()
    pd.testing.assert_frame_equal(ds.current, snapshot)
    pd.testing.assert_frame_equal(ds.original, snapshot)


def test_safe_cleaning_leaves_ambiguity_alone():
    df = pd.DataFrame({"when": ["03/04/2024", "05/06/2024"], "code": ["007", "012"], "v": ["1", "x"]})
    assert cleaning.plan_safe_steps(df) == []


def test_identical_intraday_trades_are_not_removed():
    t = pd.DataFrame({"timestamp": pd.to_datetime(["2024-01-02 09:30:00"] * 2 + ["2024-01-02 09:30:01"] * 2), "symbol": list("AABB"),
                      "price": [1.0, 1.0, 2.0, 2.0], "size": [5, 5, 5, 6]})
    assert all(s.key != "duplicates" for s in cleaning.plan_safe_steps(t))
    t["trade_id"] = [1, 1, 2, 3]
    assert any(s.key == "duplicates" for s in cleaning.plan_safe_steps(t))


def test_every_suggested_option_runs(dirty):
    suggestions = cleaning.suggest(dirty, run_checks(dirty), "ticker", "date")
    assert len(suggestions) > 8
    for s in suggestions:
        for o in s.options:
            if o.run:
                assert len(o.run(dirty).df) > 3_900
    swap = next(o for s in suggestions if s.columns == ["high", "low"] for o in s.options if "Swap" in o.label)
    fixed = swap.run(dirty).df
    assert (fixed["high"] >= fixed["low"]).all()


# ------------------------------------------------------------------ several datasets
@pytest.mark.parametrize("seed", range(6))
def test_predicted_merge_size_is_exact(seed):
    rng = np.random.default_rng(seed)
    make = lambda n: pd.DataFrame({"k": rng.choice([1.0, 2, 3, 4, 5, np.nan], n), "j": rng.choice(list("ab"), n), "v": range(n)})  # noqa: E731
    left, right = make(30), make(12)
    check = combine.check_merge(left, right, ["k", "j"], ["k", "j"])
    for how in combine.HOW:
        assert check.rows[how] == len(combine.merge(left, right, ["k", "j"], ["k", "j"], how).df)


def test_merge_warnings(dirty, reference):
    c = combine.join_key_candidates(dirty, reference)
    assert tuple(c.loc[0, ["left column", "right column"]]) == ("ticker", "symbol")
    check = combine.check_merge(dirty, reference, ["ticker"], ["symbol"])
    assert check.relation == "many-to-many" and "Many-to-many" in check.warnings[0] and check.right_unmatched == 1
    ok = combine.check_merge(dirty, reference.drop_duplicates("symbol"), ["ticker"], ["symbol"])
    assert ok.relation == "many-to-one" and ok.rows["left"] == len(dirty)
    a, b = pd.DataFrame({"k": ["1", "2"]}), pd.DataFrame({"k": [1, 2]})
    assert combine.check_merge(a, b, ["k"], ["k"]).blocking
    hint = combine.check_merge(pd.DataFrame({"k": ["aapl ", "x"]}), pd.DataFrame({"k": ["AAPL", "x"]}), ["k"], ["k"])
    assert any("ignored" in w for w in hint.warnings)


def test_schema_concat_and_comparison():
    a = pd.DataFrame({"id": [1, 2, 3], "v": [1.0, 2.0, 3.0], "only": 1})
    b = pd.DataFrame({"id": [2, 3, 4], "v": [2.0, 9.0, 4.0]})
    schema = combine.schema_comparison({"a": a, "b": b}).set_index("column")["status"]
    assert schema["id"] == "same type" and schema["only"] == "only in a"
    stacked = combine.concat({"a": a, "b": b}).df
    assert len(stacked) == 6 and stacked["source"].value_counts().tolist() == [3, 3]
    diff = combine.compare_datasets(a, b, ["id"])
    assert diff.compared == 2 and diff.only_left["id"].tolist() == [1] and diff.only_right["id"].tolist() == [4]
    assert diff.changes[["id", "first", "second"]].iloc[0].tolist() == [3, "3.0", "9.0"]
    x = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5)})
    window = combine.shared_window(combine.date_ranges({"a": x, "b": x.assign(date=x["date"] + pd.Timedelta(days=3))}))
    assert window == (pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-05"))
