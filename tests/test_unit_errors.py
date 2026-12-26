"""Item 3: decimal and unit slips, apart from outliers."""

import numpy as np
import pandas as pd
import pytest

import qde
from qde.quality import ERROR, run_checks

RNG = np.random.default_rng(3)


def panel(n=400, vol=0.02):
    out = []
    for i, t in enumerate("ABCDE"):
        out.append(pd.DataFrame({"date": pd.bdate_range("2023-01-02", periods=n), "ticker": t,
                                 "close": (20 * (i + 1) * np.exp(np.cumsum(RNG.normal(0, vol, n)))).round(2)}))
    return pd.concat(out, ignore_index=True)


def units(df, column=None):
    return [i for i in run_checks(df) if i.check == "Unit errors" and (column is None or i.columns[0] == column)]


def test_eight_slips_found_and_real_moves_left_alone():
    df = panel()
    spots = [30, 77, 399 + 50, 700, 1010, 1300, 1655, 1950]
    real = [120, 900, 1500]
    df.loc[spots, "close"] *= 100
    for r in real:
        df.loc[r, "close"] = 1.36 * df["close"][r - 5:r + 6].median()
    before = df.copy()
    issue, = units(df)
    assert sorted(issue.rows.tolist()) == sorted(spots) and issue.severity == ERROR
    table = issue.details
    assert (table["likely factor"] == 100).all() and {"row", "before", "value", "after", "ratio", "corrected"} <= set(table.columns)
    outlier_rows = {r for i in run_checks(df) if i.check == "Outliers" for r in i.rows.tolist()}
    assert not outlier_rows & set(spots)  # reported once, on their own
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("factor", [10, 1000, 1 / 10, 1 / 100])
def test_other_factors(factor):
    df = panel()
    df.loc[[60, 1111], "close"] *= factor
    issue, = units(df)
    assert issue.rows.tolist() == [60, 1111] and issue.details["likely factor"].iloc[0] == pytest.approx(factor)


def test_correction_needs_the_user():
    df = panel()
    truth = df["close"].copy()
    df.loc[[30, 700], "close"] *= 100
    d = qde.explore(df, quiet=True)
    d.clean()
    assert d.df["close"][30] == pytest.approx(100 * truth[30])  # nothing happens alone
    d.fix_units("close", rows=[30])
    assert d.df["close"][30] == pytest.approx(truth[30]) and d.df["close"][700] == pytest.approx(100 * truth[700])
    d.fix_units("close")
    np.testing.assert_allclose(d.df["close"], truth)
    with pytest.raises(qde.OperationError):
        d.fix_units("close")


def test_no_alarm_on_jumpy_or_shifting_data():
    n = 3_000
    ts = pd.date_range("2024-01-01", periods=n, freq="min")
    assert units(pd.DataFrame({"time": ts, "size": RNG.lognormal(3, 1.5, n)})) == []  # sizes jump all the time
    split = np.r_[np.full(1_500, 1000.0), np.full(1_500, 100.0)] * np.exp(np.cumsum(RNG.normal(0, 0.001, n)))
    assert units(pd.DataFrame({"time": ts, "price": split})) == []  # a 10:1 split does not come back
    assert units(panel()) == []


def test_unordered_rows_are_compared_in_time():
    df = panel().sample(frac=1, random_state=1).reset_index(drop=True)
    df.loc[5, "close"] *= 100
    issue, = units(df)
    assert issue.rows.tolist() == [5]


def test_order_sizes_that_rest_and_then_jump_are_not_errors():
    """Real order books: a size stays the same for many rows, then changes by any factor."""
    rng = np.random.default_rng(11)
    n = 40_000
    changes = rng.random(n) < 0.02
    size = pd.Series(np.where(changes, 10 ** rng.uniform(-3, 1, n), np.nan)).ffill().fillna(0.1).round(5)
    spikes = rng.choice(n, 150, replace=False)
    size.iloc[spikes] = (10 ** rng.uniform(-3, 1, 150)).round(5)
    df = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=n, freq="50ms"), "bid_sz": size})
    assert units(df) == []


def test_a_split_does_not_hide_a_slip():
    df = panel()
    df.loc[200:399, "close"] /= 10  # a real 10:1 split in the first ticker
    df.loc[100, "close"] *= 100
    issue, = units(df)
    assert issue.rows.tolist() == [100]
