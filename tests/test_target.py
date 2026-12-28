"""Change 6: how well does each column alone separate a 0/1 target?"""

import numpy as np
import pandas as pd
import pytest

import qde

N = 200
Y = np.array([0, 0, 0, 1] * 50)
RNG = np.random.default_rng(6)


def table():
    return pd.DataFrame({
        "noise": RNG.normal(size=N), "weak": Y * 0.8 + RNG.normal(size=N), "recovered": Y * 500.0 + np.arange(N) % 7,
        "last_score": 700.0 - 200 * Y + np.arange(N) % 11, "status": np.where(Y == 1, "written off", "open"), "y": Y})


def leaks(d):
    return {i.columns[0]: i for i in d._issues() if i.check == "Possible leak"}


def test_auc_of_each_column():
    d = qde.explore(table(), target="y", quiet=True)
    auc = d.auc().set_index("column")["AUC"]
    assert auc["recovered"] == 1 and auc["last_score"] == 0 and 0.35 < auc["noise"] < 0.65 and 0.6 < auc["weak"] < 0.9
    assert "y" not in auc


def test_auc_matches_the_definition():
    x = np.array([1, 2, 2, 3, 5, 5, 6, 8, 8, 9] * 3, dtype=float)
    y = np.array([0, 0, 1, 0, 1, 0, 1, 1, 0, 1] * 3)
    pairs = [(1.0 if a > b else 0.5 if a == b else 0.0) for a in x[y == 1] for b in x[y == 0]]
    got = qde.explore(pd.DataFrame({"x": x, "y": y}), target="y", quiet=True).auc()["AUC"].iloc[0]
    assert got == pytest.approx(np.mean(pairs), abs=1e-4)


def test_very_strong_columns_are_questions_and_nothing_is_dropped():
    d = qde.explore(table(), target="y", quiet=True)
    found = leaks(d)
    assert set(found) == {"recovered", "last_score", "status"}
    for issue in found.values():
        assert "possible leak: was this known at prediction time?" in issue.message and issue.priority == "decide"
    d.clean()
    assert d.columns == table().columns.tolist()


def test_filled_only_for_one_outcome():
    df = table()[["noise", "y"]].assign(collected=np.where(Y == 1, 1.0, np.nan))
    found = leaks(qde.explore(df, target="y", quiet=True))
    assert set(found) == {"collected"} and "filled in" in found["collected"].message


def test_honest_columns_raise_nothing():
    df = table()[["noise", "weak", "y"]].assign(id=[f"u{i}" for i in RNG.permutation(N)], region=["n", "s", "e", "w", "n"] * 40)
    assert leaks(qde.explore(df, target="y", quiet=True)) == {}  # a unique text id would separate perfectly if it were measured on itself


def test_booleans_dates_and_missing_targets():
    df = table().assign(y=pd.array([bool(v) for v in Y], dtype="boolean"), closed=pd.Timestamp("2024-01-01") + pd.to_timedelta(Y * 90 + np.arange(N) % 5, unit="D"))
    df.loc[[0, 3], "y"] = pd.NA
    assert "closed" in leaks(qde.explore(df, target="y", quiet=True))


def test_without_a_target_everything_is_as_before():
    d = qde.explore(table(), quiet=True)
    assert leaks(d) == {}
    with pytest.raises(qde.OperationError, match="target"):
        d.auc()


def test_targets_that_do_not_fit(capsys):
    with pytest.raises(qde.OperationError):
        qde.explore(table(), target="nope")
    d = qde.explore(table(), target="noise")
    assert "0/1" in capsys.readouterr().out and leaks(d) == {}
    with pytest.raises(qde.OperationError, match="0/1"):
        d.auc()
    gone = qde.explore(table(), target="y", quiet=True).drop("y")
    assert leaks(gone) == {} and "no longer" in gone.report()


def test_a_file_can_have_a_target_too(tmp_path):
    table().to_csv(tmp_path / "t.csv", index=False)
    assert "recovered" in leaks(qde.load(tmp_path / "t.csv", target="y", quiet=True))
