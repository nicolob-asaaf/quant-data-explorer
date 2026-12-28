"""Change 4: numbers that stand for 'missing'."""

import numpy as np
import pandas as pd
import pytest

import qde
from qde.quality import run_checks


def column(values, name="dti"):
    return pd.DataFrame({name: np.asarray(values, dtype=float), "k": np.arange(len(values)) % 7})


def codes(df):
    return [(i.columns[0], i.examples, i.count) for i in run_checks(df) if i.check == "Placeholder for missing"]


BASE = [8.5, 12.0, 15.5, 18.0, 21.0, 24.5, 28.0, 33.0, 11.0, 19.5] * 20


@pytest.mark.parametrize("code", [999, 9999, -999, -1])
def test_repeated_extreme_codes(code):
    df = column(BASE + [code] * 4)
    assert codes(df) == [("dti", str(code), 4)]
    issue, = [i for i in run_checks(df) if i.check == "Placeholder for missing"]
    assert issue.label == "Possible code for missing" and "possible code for missing" in issue.message
    assert not [i for i in run_checks(df) if i.check == "Outliers"]


def test_a_code_is_found_even_next_to_a_long_tail():
    """The loan table: debt ratios with a few honest values of several hundred, and 999 for unknown."""
    df = column(BASE + [120.0, 260.0, 410.0, 640.0, 880.0] + [999] * 6)
    assert codes(df) == [("dti", "999", 6)]


def test_zero_scores_mean_missing():
    assert codes(column([700, 645, 712, 688, 590, 805, 660, 731] * 30 + [0] * 3, "fico")) == [("fico", "0", 3)]


@pytest.mark.parametrize("values", [
    list(range(1, 1_000)) + [999, 999],  # 999 is an ordinary value here
    BASE + [999],  # once only
    BASE + [999, 999, 999, 5_000, 7_000],  # not the largest value
    [-1.0, 0.0, 1.0] * 60,  # a direction
    list(np.random.default_rng(0).normal(0, 1, 300).round(1)) + [-1.0, -1.0, -1.0],  # returns around zero
    [0.0, 0.0, 250.0, 310.0, 275.0] * 40,  # zero is common: no fee
])
def test_ordinary_numbers_are_not_codes(values):
    assert codes(column(values)) == []


def test_nothing_is_replaced_automatically():
    d = qde.explore(column(BASE + [999] * 4), quiet=True).clean()
    assert (d.df["dti"] == 999).sum() == 4
    d.replace("dti", {999: None})
    assert d.df["dti"].isna().sum() == 4
