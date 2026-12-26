"""Item 5: features that deserve a second look before modelling."""

import numpy as np
import pandas as pd
import pytest

import qde

RNG = np.random.default_rng(5)
N = 2_000


@pytest.fixture()
def base():
    ret = RNG.normal(size=N)
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=N), "good": 0.1 * ret + RNG.normal(size=N), "noise": RNG.normal(size=N),
                         "target": ret})


def features(out):
    return set(out["feature"]) if len(out) else set()


def test_copy_of_the_target(base):
    base["copy"] = 3 * base["target"] + 1 + RNG.normal(0, 0.001, N)
    out = qde.explore(base, quiet=True).leaks("target")
    assert features(out) == {"copy"}


def test_future_values(base):
    base["target"] = base["target"].cumsum()  # a trending target, where every level looks related
    base["tomorrow"] = base["target"].shift(-1) + RNG.normal(0, 0.01, N)
    base["yesterday"] = base["target"].shift(1)
    out = qde.explore(base, quiet=True).leaks("target", time="date").set_index("feature")
    assert "future" in out.loc["tomorrow", "finding"] and "1 step" in out.loc["tomorrow", "finding"]
    assert "yesterday" not in out.index or "future" not in out.loc["yesterday", "finding"]


def test_future_within_each_identifier_and_shuffled_rows():
    frames = []
    for t in "ABC":
        y = RNG.normal(size=400)
        frames.append(pd.DataFrame({"ticker": t, "date": pd.date_range("2024-01-01", periods=400), "ret": y, "next": np.r_[y[2:], np.nan, np.nan],
                                    "x": RNG.normal(size=400)}))
    df = pd.concat(frames).sample(frac=1, random_state=0).reset_index(drop=True)
    out = qde.explore(df, quiet=True).leaks("ret", time="date")
    assert features(out) == {"next"} and "2 steps" in out["finding"].iloc[0]


def test_yes_no_target_and_gaps_that_give_it_away():
    default = RNG.random(N) < 0.2
    df = pd.DataFrame({"income": RNG.normal(3000, 500, N), "days_late": np.where(default, 90, 0) + RNG.integers(0, 20, N),
                       "recovered_amount": np.where(default, RNG.normal(500, 90, N), np.nan), "status": np.where(default, "written off", "open"),
                       "default": np.where(default, "yes", "no")})
    out = qde.explore(df, quiet=True).leaks("default")
    assert features(out) == {"days_late", "recovered_amount", "status"}


def test_wording_and_columns(base, capsys):
    base["copy"] = base["target"]
    d = qde.explore(base)
    out = d.leaks("target")
    assert {"feature", "finding", "rows", "example", "why it matters", "what you can do"} <= set(out.columns)
    text = (capsys.readouterr().out + out.to_string()).lower()
    assert "check this" in text and "is a leak" not in text and "is leakage" not in text


def test_clean_features_raise_nothing(base, capsys):
    out = qde.explore(base).leaks("target")
    assert len(out) == 0 and "does not prove" in capsys.readouterr().out
    walk = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=N), "x": RNG.normal(size=N).cumsum(), "y": RNG.normal(size=N).cumsum()})
    assert not any("future" in f for f in qde.explore(walk, quiet=True).leaks("y").get("finding", []))


def test_mistakes_are_explained(base):
    with pytest.raises(qde.OperationError):
        qde.explore(base, quiet=True).leaks("nope")
    with pytest.raises(qde.OperationError, match="one value"):
        qde.explore(base.assign(k=1), quiet=True).leaks("k")
