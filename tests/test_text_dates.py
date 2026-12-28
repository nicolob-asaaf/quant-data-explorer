"""Change 5: dates stored as text, with the call that converts them."""

import pandas as pd
import pytest

import qde
from qde.quality import run_checks

EXPECTED = {
    "Dec-2015": (["Dec-2015", "Jan-2016", "Mar-2016"], "%b-%Y", "2015-12-01"),
    "2015-12-01": (["2015-12-01", "2016-01-15", "2016-02-28"], "%Y-%m-%d", "2015-12-01"),
    "31/12/2015": (["31/12/2015", "01/01/2016", "15/01/2016"], "%d/%m/%Y", "2015-12-31"),
    "12/31/2015": (["12/31/2015", "01/01/2016", "01/15/2016"], "%m/%d/%Y", "2015-12-31"),
    "31-Dec-2015": (["31-Dec-2015", "01-Jan-2016", "15-Jan-2016"], "%d-%b-%Y", "2015-12-31"),
    "with AM and PM": (["12/31/2015 02:30 PM", "01/15/2016 11:00 AM", "01/20/2016 09:15 AM"], "%m/%d/%Y %I:%M %p", "2015-12-31 14:30"),
    "20151201 10:30": (["2015-12-01 10:30", "2015-12-02 11:00", "2015-12-03 09:15"], "%Y-%m-%d %H:%M", "2015-12-01 10:30"),
}


def dates(df):
    return [i for i in run_checks(df) if "to_datetime" in i.meta.get("code", "")]


@pytest.mark.parametrize("name", EXPECTED)
def test_the_exact_call(name):
    values, fmt, first = EXPECTED[name]
    df = pd.DataFrame({"issue_d": values * 10, "x": range(30)})
    issue, = dates(df)
    call = f"df['issue_d'] = pd.to_datetime(df['issue_d'], format='{fmt}')"
    assert issue.meta["code"] == call and call in issue.treatment and issue.priority == "fix"
    scope = {"df": df.copy(), "pd": pd}
    exec(call, scope)
    assert scope["df"]["issue_d"][0] == pd.Timestamp(first)


def test_day_or_month_first_is_the_users_decision():
    df = pd.DataFrame({"when": ["01/12/2015", "02/11/2015", "03/10/2015"] * 10, "x": range(30)})
    issue, = dates(df)
    assert issue.check == "Ambiguous dates" and issue.priority == "decide"
    assert "format='%d/%m/%Y'" in issue.meta["code"] and "format='%m/%d/%Y'" in issue.meta["code"]
    assert "2015-12-01" in issue.meta["code"] and "2015-01-12" in issue.meta["code"]  # what each choice would mean


def test_gaps_spaces_and_unreadable_values_are_handled():
    df = pd.DataFrame({"d": ([" Dec-2015", "Jan-2016", None, "n/a"] * 10), "x": range(40)})
    issue, = dates(df)
    scope = {"df": df.copy(), "pd": pd}
    exec(issue.meta["code"], scope)
    assert scope["df"]["d"].notna().sum() == 20 and scope["df"]["d"][0] == pd.Timestamp("2015-12-01")


def test_mixed_formats_get_code_that_works():
    df = pd.DataFrame({"d": ["2015-12-01", "31/12/2015", "Dec-2015"] * 10, "x": range(30)})
    issue, = dates(df)
    scope = {"df": df.copy(), "pd": pd}
    exec(issue.meta["code"], scope)
    assert scope["df"]["d"].tolist()[:3] == [pd.Timestamp("2015-12-01"), pd.Timestamp("2015-12-31"), pd.Timestamp("2015-12-01")]


def test_month_dates_become_the_time_axis_and_the_plain_script_agrees(tmp_path):
    path = tmp_path / "l.csv"
    months = pd.date_range("2010-01-01", periods=48, freq="MS").strftime("%b-%Y")
    pd.DataFrame({"issue_d": months, "x": range(48)}).to_csv(path, index=False)
    d = qde.load(path, quiet=True)
    assert d.time().frequency == "monthly"
    d.clean()
    scope = {}
    exec(d.script(plain=True).replace('df.to_csv("cleaned.csv", index=False)', ""), scope)
    pd.testing.assert_frame_equal(scope["df"], d.df)


@pytest.mark.parametrize("values", [
    ["AAPL-2015", "MSFT-2016", "GOOG-2016"], ["1-2", "3-0", "2-2"], ["A/12/2015", "B/11/2015", "C/10/2015"], ["36 months", "60 months", "12 months"],
    ["Mayor-2015", "Decor-2016", "Junk-2016"]])
def test_text_that_only_resembles_a_date(values):
    assert dates(pd.DataFrame({"code": values * 10, "x": range(30)})) == []


def test_real_datetimes_raise_nothing():
    assert dates(pd.DataFrame({"d": pd.date_range("2024-01-01", periods=30), "x": range(30)})) == []


def test_many_date_columns_are_one_finding_with_all_calls(capsys):
    df = pd.DataFrame({f"d{k}": ["Dec-2015", "Jan-2016", "Mar-2016"] * 10 for k in range(6)})
    d = qde.explore(df, quiet=False)
    n = d.issues().index[d.issues()["problem"] == "Dates stored as text"]
    capsys.readouterr()
    assert len(n) == 1
    d.rows(n[0])
    assert capsys.readouterr().out.count("pd.to_datetime(") == 6
