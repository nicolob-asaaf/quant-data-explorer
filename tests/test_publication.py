"""Item 4: when a value became known."""

import numpy as np
import pandas as pd
import pytest

import qde
from qde.quality import run_checks

RNG = np.random.default_rng(4)
DAYS = pd.bdate_range("2023-01-02", periods=300)


def pub(df):
    return [i for i in run_checks(df) if i.check == "Publication delay"]


@pytest.mark.parametrize("name", ["published_at", "available_at", "release_date", "publicationDate", "announced_on"])
def test_two_days_after(name):
    df = pd.DataFrame({"date": DAYS, name: DAYS + pd.Timedelta(days=2), "cpi": RNG.normal(size=300)})
    df.loc[10, name] = DAYS[10] + pd.Timedelta(days=9)
    issue, = pub(df)
    assert "2 days" in issue.message and "9 days" in issue.message and "future" in issue.message
    assert "pd.merge_asof(" in issue.meta["code"] and f"right_on='{name}'" in issue.meta["code"]


def test_the_code_avoids_the_future():
    macro = pd.DataFrame({"date": DAYS, "published_at": DAYS + pd.Timedelta(days=2), "cpi": np.arange(300.0)})
    left = pd.DataFrame({"date": DAYS})
    issue, = pub(macro)
    scope = {"pd": pd, "left": left, "table": macro}
    exec(issue.meta["code"], scope)
    joined = scope["joined"]
    known = joined.dropna(subset=["cpi"])
    assert len(joined) == 300 and (known["published_at"] < known["date"]).all()


def test_identifier_goes_into_by_and_text_dates_work():
    df = pd.concat([pd.DataFrame({"date": DAYS.strftime("%Y-%m-%d"), "ticker": t, "release_date": (DAYS + pd.Timedelta(days=30)).strftime("%Y-%m-%d"),
                                  "eps": RNG.normal(size=300)}) for t in "AB"], ignore_index=True)
    issue, = pub(df)
    assert "by='ticker'" in issue.meta["code"] and "30 days" in issue.message


def test_joining_on_the_event_date_warns(capsys):
    macro = pd.DataFrame({"date": DAYS, "published_at": DAYS + pd.Timedelta(days=2), "cpi": 1.0})
    check = qde.check_merge(pd.DataFrame({"date": DAYS, "px": 1.0}), macro, on="date")
    assert any("published_at" in w and "future" in w for w in check.warnings)


def test_no_alarm_without_a_delay():
    assert pub(pd.DataFrame({"date": DAYS, "available_at": DAYS, "x": 1.0})) == []
    assert pub(pd.DataFrame({"date": DAYS, "x": 1.0})) == []
    assert pub(pd.DataFrame({"trade_date": DAYS, "settlement_date": DAYS + pd.Timedelta(days=2)})) == []
