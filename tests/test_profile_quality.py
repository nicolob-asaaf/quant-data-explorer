import numpy as np
import pandas as pd
import pytest

from qde import plots, profiling, static, temporal
from qde.quality import ERROR, INFO, REVIEW, run_checks


def find(issues, check, column=None):
    return [i for i in issues if i.check == check and (column is None or column in i.columns)]


def test_overview_finds_structure(dirty):
    o = profiling.overview(dirty)
    assert o.rows == 4075 and o.duplicate_rows == 18
    assert set(o.key) == {"ticker", "date"} and o.time_columns == ["date"] and o.entity_columns[0] == "ticker"
    assert o.missing_cells == int(dirty.isna().sum().sum())


def test_planted_problems_are_found(dirty):
    issues = run_checks(dirty)
    assert find(issues, "Placeholder for missing", "volume")[0].count == 12
    assert find(issues, "Impossible values", "volume")[0].count == 3
    assert next(i for i in issues if i.columns == ["high", "low"]).count == 4
    assert find(issues, "Inconsistent date formats", "date")[0].count == 150
    assert find(issues, "Duplicated columns", "close_copy")
    assert find(issues, "Constant columns", "currency")[0].severity == INFO
    assert find(issues, "Missing dates by identifier")[0].count == 15
    gap = find(issues, "Missing time intervals")[0]
    assert gap.count == 3 and len(gap.details) == 1  # the holidays are not reported


def test_clean_normal_data_is_not_flagged():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"date": pd.bdate_range("2024-01-02", periods=500), "price": 100 + rng.normal(size=500),
                       "ret": rng.normal(size=500) / 100})
    assert [i for i in run_checks(df) if i.severity == ERROR] == []
    assert not find(run_checks(df), "Impossible values", "ret")


def test_heavy_tails_are_not_called_errors():
    v = np.random.default_rng(2).lognormal(0, 2, 5_000)
    outliers = find(run_checks(pd.DataFrame({"amount": v, "k": np.arange(5_000) % 7})), "Outliers", "amount")
    assert outliers and all(i.severity == INFO for i in outliers)


def test_outliers_are_judged_within_each_ticker():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"ticker": np.repeat(["LOW", "HIGH"], 200), "price": np.r_[rng.normal(10, 0.1, 200), rng.normal(1000, 5, 200)]})
    df.loc[0, "price"] = 1000.0  # ordinary overall, absurd for LOW
    issue = find(run_checks(df), "Outliers", "price")[0]
    assert issue.rows.tolist() == [0] and issue.severity == REVIEW


def test_typos_formats_types_and_ids():
    n = 200
    df = pd.DataFrame({
        "order_id": [*range(n - 1), 5], "sector": ["Technology"] * 100 + ["Energy"] * 98 + ["Techology", "ENERGY"],
        "amount": ["1.5"] * (n - 1) + ["oops"], "when": ["03/04/2024", "05/06/2024"] * (n // 2)})
    issues = run_checks(df)
    assert find(issues, "Duplicate identifiers", "order_id")
    assert find(issues, "Unexpected categories", "sector")[0].meta["mapping"] == {"Techology": "Technology"}
    assert find(issues, "Inconsistent formatting", "sector")[0].count == 1
    assert find(issues, "Invalid data type", "amount")[0].rows.tolist() == [n - 1]
    assert find(issues, "Ambiguous dates", "when")


@pytest.mark.parametrize("df", [
    pd.DataFrame(), pd.DataFrame({"a": []}), pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [None, None]}),
    pd.DataFrame({"a": [[1], [2], [1]], "b": [1, "x", None]}), pd.DataFrame({"a": [np.inf, -np.inf, 1.0]}),
    pd.DataFrame({"d": pd.to_datetime(["2024-01-01", None]).tz_localize("UTC")}), pd.DataFrame({"c": pd.Categorical(["a", None, "b"])}),
    pd.DataFrame({"i": pd.array([1, None, 3], dtype="Int64"), "f": pd.array([True, None, False], dtype="boolean")}),
])
def test_unusual_frames_do_not_crash(df):
    from qde.cleaning import plan_safe_steps
    from qde.loading import nested_to_text

    df = nested_to_text(df)
    profiling.overview(df), profiling.describe_numeric(df), profiling.describe_categorical(df)
    run_checks(df), plan_safe_steps(df), plots.auto_plots(df)
    for view in static.MISSINGNO_VIEWS:
        static.missing_figure(df, view)


# ------------------------------------------------------------------ time
@pytest.mark.parametrize("freq,label", [("B", "business daily"), ("D", "calendar daily"), ("W", "weekly"), ("MS", "monthly"),
                                        ("QS", "quarterly"), ("5min", "every 5 min"), ("h", "every 1 hour")])
def test_frequency(freq, label):
    assert temporal.infer_frequency(pd.date_range("2024-01-01", periods=60, freq=freq))[0] == label


def test_weekends_and_holidays_are_not_missing():
    days = pd.bdate_range("2024-01-02", "2024-12-30").difference(pd.to_datetime(["2024-03-29", "2024-07-04", "2024-12-25"]))
    r = temporal.analyze(pd.DataFrame({"date": days.delete(100)}), "date")
    assert len(r.gaps) == 4 and len(r.unexplained) == 1 and r.unexplained["missing"].iloc[0] == 1


def test_overnight_breaks_are_expected_but_session_gaps_are_not():
    days = pd.bdate_range("2024-03-04", periods=10)
    stamps = pd.DatetimeIndex(np.concatenate([pd.date_range(d + pd.Timedelta("9h"), periods=60, freq="min") for d in days]))
    r = temporal.analyze(pd.DataFrame({"ts": stamps.delete(range(20, 25))}), "ts")
    assert len(r.unexplained) == 1 and r.unexplained["missing"].iloc[0] == 5
    assert (r.gaps["status"] == "expected").sum() == 9


def test_coverage_by_identifier(dirty):
    cover = temporal.coverage(dirty, "date", "ticker").set_index("ticker")
    assert cover.loc["ECHO", "missing"] == 15 and cover["missing"].sum() == 15
    assert len(temporal.missing_for_entity(dirty, "date", "ticker", "ECHO")) == 15


# ------------------------------------------------------------------ plots
def test_line_reduction_keeps_spikes():
    y = np.zeros(1_000_000)
    y[123_456], y[654_321] = 99, -99
    x, r = plots.reduce_line(np.arange(len(y)), y, 1_000)
    assert len(x) <= 1_100 and r.max() == 99 and r.min() == -99 and (np.diff(x) > 0).all()


def test_scatter_sample_keeps_extremes():
    df = pd.DataFrame({"a": np.arange(100_000.0), "b": 0.0})
    s = plots.sample_rows(df, 1_000, ["a"])
    assert s["a"].min() == 0 and s["a"].max() == 99_999 and len(s) <= 1_050


def test_histogram_counts_every_row():
    df = pd.DataFrame({"a": np.random.default_rng(0).normal(size=50_000)})
    assert sum(plots.histogram(df, "a").data[0].y) == 50_000


def test_missingno_views(dirty):
    for view in static.MISSINGNO_VIEWS:
        fig, _ = static.missing_figure(dirty, view)
        assert static.to_png(fig)[:4] == b"\x89PNG"
    big = pd.DataFrame({"a": np.where(np.arange(50_000) % 7, 1.0, np.nan), "b": 1})
    assert "10th row" in static.missing_figure(big, "Matrix")[1]
    assert static.to_png(static.quick_look(dirty))[:4] == b"\x89PNG"
