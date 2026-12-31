"""Traps found in public credit, power and order-flow data, rebuilt as small tables."""

import numpy as np
import pandas as pd
import pytest

import qde
from qde.quality import run_checks
from tests.test_fixes import check_all

RNG = np.random.default_rng(8)


def find(df, check, target=None):
    return [i for i in run_checks(df, target) if check in (i.check, i.title)]


# ---- order books
def test_sizes_on_both_sides_of_the_book_are_not_prices():
    n = 400
    df = pd.DataFrame({f"{side}_{c}": RNG.gamma(2, 500, n) for side in ("bids", "asks") for c in ("notional_0", "limit_notional_1")})
    df["BidDOM_0"], df["AskDOM_0"] = RNG.integers(1, 90, n), RNG.integers(1, 90, n)
    df["BidVolume"], df["AskVolume"] = RNG.poisson(3, n), RNG.poisson(3, n)
    assert find(df, "Impossible values") == []


def test_crossed_prices_are_still_found():
    bid = 100 + RNG.normal(0, 0.1, 300)
    df = pd.DataFrame({"bid_px_1": bid, "ask_px_1": bid + 0.01})
    df.loc[[5, 9], "bid_px_1"] += 0.05
    assert [i.count for i in find(df, "Impossible values")] == [2]


# ---- credit
def test_two_codes_at_the_top_of_a_count():
    late = np.r_[np.zeros(900), RNG.integers(1, 14, 90), [96] * 5, [98] * 20].astype(int)
    codes = find(pd.DataFrame({"times_late": RNG.permutation(late), "x": RNG.normal(size=len(late))}), "Possible code for missing")
    assert {i.meta["values"][0]: i.count for i in codes} == {96: 5, 98: 20}


def test_99_for_an_unknown_year_and_not_as_a_percentage():
    year = np.r_[RNG.integers(20, 70, 500), [99] * 7]
    assert [i.count for i in find(pd.DataFrame({"yob": year, "x": RNG.normal(size=507)}), "Possible code for missing")] == [7]
    share = np.r_[RNG.integers(0, 100, 500), [99] * 7]
    assert find(pd.DataFrame({"share": share, "x": RNG.normal(size=507)}), "Possible code for missing") == []
    tail = np.r_[RNG.poisson(1, 500), [9, 12, 15, 21, 21]]
    assert find(pd.DataFrame({"claims": tail, "x": RNG.normal(size=505)}), "Possible code for missing") == []


def test_applicants_younger_than_everyone_else():
    df = pd.DataFrame({"age": np.r_[RNG.integers(21, 80, 500), [0], [0.5]], "x": RNG.normal(size=502)})
    issue, = find(df, "Impossible values")
    assert issue.count == 2 and "21" in issue.message
    children = pd.DataFrame({"age": RNG.integers(0, 80, 500), "x": RNG.normal(size=500)})
    assert find(children, "Impossible values") == []


def test_the_same_number_in_another_shape():
    p = RNG.uniform(0.01, 0.99, 400)
    df = pd.DataFrame({"recovery": p, "logit": np.log(p / (1 - p)), "other": RNG.normal(size=400)})
    issue, = find(df, "Potentially duplicated columns")
    assert issue.columns == ["recovery", "logit"] and "same order" in issue.message
    close = pd.DataFrame({"a": p, "b": p + RNG.normal(0, 0.02, 400)})
    assert find(close, "Potentially duplicated columns") == []


def test_a_target_of_two_words():
    y = np.array(["no", "yes", "yes"] * 60)
    df = pd.DataFrame({"approved": y, "spent": np.where(y == "yes", 50.0 + np.arange(180), 0), "x": RNG.normal(size=180)})
    d = qde.explore(df, target="approved", quiet=True)
    assert d.auc()["column"][0] == "spent" and [i.columns for i in d._issues() if i.check == "Possible leak"] == [["spent"]]
    with pytest.raises(qde.OperationError):
        qde.explore(df.assign(approved=["a", "b", "c"] * 60), target="approved", quiet=True).auc()


def test_old_excel_files_name_the_library(tmp_path):
    (tmp_path / "x.xls").write_bytes(b"junk")
    with pytest.raises(qde.LoadError):
        qde.load(tmp_path / "x.xls")


# ---- why is it missing?
def auction(stocks=5, days=20, slots=20):
    ix = pd.MultiIndex.from_product([range(days), range(0, slots * 10, 10), range(stocks)], names=["date_id", "seconds", "stock_id"]).to_frame(index=False)
    n = len(ix)
    ix["bid"] = 1 + RNG.normal(0, 0.002, n)
    ix["near_price"] = np.where(ix["seconds"] < 100, np.nan, 1 + RNG.normal(0, 0.002, n))
    ix["close_price"] = (1 + RNG.normal(0, 0.003, days * stocks))[ix["date_id"] * stocks + ix["stock_id"]]
    ix["target"] = RNG.normal(size=n)
    return ix


def test_a_gap_that_follows_another_column():
    issue, = find(auction(), "Missing values")
    assert "near_price is missing exactly when seconds is below 100" in issue.message.replace("`", "")
    loose = auction()
    loose["near_price"] = loose["bid"].mask(RNG.random(len(loose)) < 0.4)
    assert "exactly when" not in find(loose, "Missing values")[0].message
    words = pd.DataFrame({"plan": ["a", "b", "c", "a"] * 50, "fee": [1.0, np.nan, 2, 3] * 50})
    assert "`fee` is missing exactly when `plan` is 'b'" in find(words, "Missing values")[0].message


def test_one_value_for_the_whole_day_may_come_from_its_end():
    df = auction()
    issue, = find(df, "Possible look-ahead")
    assert issue.columns == ["close_price"] and issue.priority == "decide" and "known" in issue.message
    fixed = df.assign(close_price=df["bid"], sector=df["stock_id"] % 3, beta=df["stock_id"] * 0.1)
    assert find(fixed, "Possible look-ahead") == []  # an attribute of the stock is no news of the day
    earlier = df.rename(columns={"close_price": "prev_close"})
    assert find(earlier, "Possible look-ahead") == []


def test_copies_are_certain_when_every_day_is_complete_without_them():
    df = auction()
    copies = pd.concat([df, df.iloc[[7, 80]]], ignore_index=True)
    issue, = find(copies, "Duplicate rows")
    assert issue.priority == "fix" and "20 rows" in issue.message
    trades = pd.DataFrame({"time": pd.Timestamp("2024-01-02 09:30") + pd.to_timedelta(np.sort(RNG.integers(0, 500, 400)), unit="s"), "price": 100.0, "size": 100})
    assert find(trades, "Duplicate rows")[0].priority == "decide"


# ---- power
def hourly(zone):
    t = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h", tz=zone).tz_localize(None)
    return pd.DataFrame({"hour_start": t, "price": 40 + 10 * np.sin(np.arange(len(t)) / 24) + RNG.normal(size=len(t))})


@pytest.mark.parametrize("zone", ["Europe/Paris", "America/New_York"])
def test_the_clock_change_is_no_lost_hour(zone):
    issue, = find(hourly(zone), "Missing time intervals")
    assert issue.priority == "just know" and "clock" in issue.message
    lost = hourly(zone).drop(index=[3000])
    assert find(lost, "Missing time intervals")[0].priority == "decide"


def test_the_repeated_hour_in_autumn_is_real():
    a, b = hourly("Europe/Paris").assign(zone="A"), hourly("Europe/Paris").assign(zone="B")
    issue, = find(pd.concat([a, b], ignore_index=True), "Duplicate identifiers")
    assert issue.priority == "just know" and "clock" in issue.message


def test_a_settlement_period_is_part_of_the_key():
    days = pd.date_range("2023-01-01", periods=60)
    df = pd.DataFrame([(d, p) for d in days for p in range(1, 49)], columns=["Settlement Date", "Settlement Period"])
    df["volume_net"] = RNG.normal(size=len(df))
    d = qde.explore(df, quiet=True)
    assert d.overview() is not None and "Settlement Date + Settlement Period" in " ".join(d.report().split())
    assert find(df, "Missing dates by identifier") == []


def test_negative_power_prices_are_normal():
    df = pd.DataFrame({"price_eur_mwh": np.r_[RNG.normal(50, 5, 300), [-5.0, -9.0, 0.0]]})
    assert all(i.priority == "just know" for i in find(df, "Impossible values"))


# ---- layout
def test_date_and_time_in_two_columns():
    t = pd.Timestamp("2024-01-02 09:00") + pd.to_timedelta(np.arange(300) * 7, unit="min")
    df = pd.DataFrame({"Date": t.strftime("%Y/%m/%d"), "Time": t.strftime("%H:%M:%S"), "last": 100 + RNG.normal(size=300)})
    issue, = find(df, "Date and time apart")
    d, _ = check_all(df)
    scope = {"df": df.copy()}
    exec("import pandas as pd\n" + issue_code(d, "Date and time apart"), scope)
    assert (pd.to_datetime(scope["df"]["datetime"]).to_numpy() == t.to_numpy()).all()
    assert find(df.drop(columns="Time"), "Date and time apart") == []
    assert find(df.assign(stamp=t), "Date and time apart") == []


def issue_code(d, title):
    return next(i.code for i in d._issues() if title in (i.check, i.title))


def test_a_market_closed_every_saturday_has_no_gaps():
    days = pd.date_range("2024-01-01", periods=120)
    df = pd.DataFrame({"date": days[days.dayofweek != 5]}).assign(x=lambda f: RNG.normal(size=len(f)))
    assert find(df, "Missing time intervals") == []


def test_the_saved_index_goes_and_the_real_column_stays():
    df = pd.DataFrame({"Unnamed: 0": range(100), "hour": range(100), "x": RNG.normal(size=100)})
    issue, = find(df, "Duplicated columns")
    assert "Drop `Unnamed: 0`" in issue.treatment


def test_the_new_code_runs():
    for df in (auction(), hourly("Europe/Paris"), pd.concat([auction(), auction().iloc[:3]], ignore_index=True)):
        check_all(df)
