"""Item 1: copies hidden behind a fresh identifier."""

import numpy as np
import pandas as pd

import qde
from qde.quality import INFO, REVIEW, run_checks

RNG = np.random.default_rng(1)


def orders(n=1080, copies=15):
    base = pd.DataFrame({"customer": RNG.choice(["a", "b", "c", "d"], n), "amount": RNG.normal(100, 20, n).round(2),
                         "when": pd.Timestamp("2024-01-01") + pd.to_timedelta(RNG.integers(0, 9_000_000, n), unit="s")})
    df = pd.concat([base, base.iloc[RNG.choice(n, copies, replace=False)]], ignore_index=True)
    df.insert(0, "row_id", range(1, len(df) + 1))
    return df


def hidden(df):
    return [i for i in run_checks(df) if i.check == "Copies hidden by an identifier"]


def test_copies_with_a_new_row_id_are_counted():
    df = orders()
    assert not df.duplicated().any()
    issue, = hidden(df)
    assert issue.count == 15 and issue.severity == REVIEW and issue.meta["ignored"] == ["row_id"]
    assert "0 rows" in issue.message and "15 rows" in issue.message  # both counts
    assert len(issue.rows) == 30  # each copy next to its original
    assert "15" in " ".join(qde.profiling.overview(df).sentences)


def test_they_are_never_deleted_automatically():
    d = qde.explore(orders(), quiet=True)
    d.clean()
    assert len(d) == 1095
    d.drop_duplicates(["customer", "amount", "when"])  # the user's own decision
    assert len(d) == 1080


def test_text_ids_and_two_ids_at_once():
    df = orders()
    df["uuid"] = [f"u{i:05}x" for i in RNG.permutation(len(df))]
    issue, = hidden(df)
    assert issue.count == 15 and set(issue.meta["ignored"]) == {"row_id", "uuid"}


def test_no_alarm_when_repeats_are_ordinary():
    assert hidden(orders(copies=0)) == []
    n = 2_000  # only 3 × 2 × 4 combinations exist, so repeats mean nothing
    survey = pd.DataFrame({"respondent_id": range(n), "sex": RNG.choice(["f", "m"], n), "vote": RNG.choice(["x", "y", "z"], n),
                           "region": RNG.integers(1, 5, n)})
    assert all(i.severity == INFO for i in hidden(survey))
    series = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=300), "level": RNG.integers(1, 5, 300), "flag": 1})
    assert hidden(series) == []  # a unique date is a time axis, not an identifier
