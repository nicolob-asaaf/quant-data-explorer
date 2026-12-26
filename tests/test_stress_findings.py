"""Problems that the stress test exposed."""

import numpy as np
import pandas as pd

import qde
from qde.parsing import parse_datetime
from qde.quality import INFO, REVIEW, run_checks

RNG = np.random.default_rng(9)


def test_filled_only_after_the_outcome_with_one_value():
    bad = RNG.random(1_000) < 0.2
    df = pd.DataFrame({"x": RNG.normal(size=1_000), "collected": np.where(bad, 1.0, np.nan), "default": np.where(bad, "yes", "no")})
    assert qde.explore(df, quiet=True).leaks("default")["feature"].tolist() == ["collected"]


def test_columns_that_repeat_each_other_do_not_make_copies_look_real():
    v = RNG.normal(size=200).round(3)
    df = pd.DataFrame({"id": range(200), "currency": "EUR", "v": v, "v2": v, "cents": v * 100})
    assert df.drop(columns="id").duplicated().any()  # a few equal values, by chance
    assert all(i.severity == INFO for i in run_checks(df) if i.check == "Copies hidden by an identifier")


def test_a_single_row_is_still_checked():
    found = {(i.check, i.columns[0]) for i in run_checks(pd.DataFrame({"date": ["2024-01-02"], "price": [-5.0]}))}
    assert ("Impossible values", "price") in found


def test_mixed_offsets_are_mentioned():
    df = pd.DataFrame({"t": ["2024-01-01T10:00:00+01:00", "2024-01-01T10:00:00+00:00"] * 20, "x": range(40)})
    issue, = [i for i in run_checks(df) if i.check == "Mixed time zones"]
    assert issue.severity == REVIEW and "+01:00" in issue.examples
    summer = pd.date_range("2024-03-29", periods=100, freq="h", tz="Europe/Berlin")
    local = pd.DataFrame({"t": [t.isoformat() for t in summer], "x": RNG.normal(size=100)})
    assert [i.severity for i in run_checks(local) if i.check == "Mixed time zones"] == [INFO]  # one clock change


def test_the_date_cache_never_mixes_columns_up():
    a = pd.Series(pd.date_range("2024-01-01", periods=60_000, freq="min").strftime("%Y-%m-%d %H:%M"))
    b = a.copy()
    b.iloc[30_000] = "2030-01-01 00:00"
    first, second = parse_datetime(a).values, parse_datetime(b).values
    assert second.iloc[30_000] == pd.Timestamp("2030-01-01") and first.iloc[30_000] != second.iloc[30_000]
    moved = a.set_axis(range(5, 60_005))
    assert parse_datetime(moved).values.index[0] == 5


def test_the_basic_missing_chart_hides_no_gap():
    from qde.basic import missing

    df = pd.DataFrame({"a": np.ones(50_000), "b": 1})
    df.loc[[7, 12_345, 49_998], "a"] = np.nan
    image = missing(df, "Matrix").axes[0].images[0].get_array()
    assert (np.asarray(image)[:, 0] == 0).sum() == 3 and (np.asarray(image)[:, 1] == 1).all()
