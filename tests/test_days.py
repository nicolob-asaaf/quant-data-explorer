"""Does every stock (or store, or sensor) have the same days?"""

import contextlib
import io

import numpy as np
import pandas as pd
import pytest

import qde
from qde.profiling import find_entity_columns
from qde.quality import run_checks
from tests.test_fixes import check_all, options


def panel(stocks=6, days=40, per_day=3, lack=None, dates=False):
    """One row per stock, day and time slot; ``lack`` maps a stock to the days it does not have."""
    ix = pd.MultiIndex.from_product([range(days), range(per_day), range(stocks)], names=["date_id", "seconds_in_bucket", "stock_id"]).to_frame(index=False)
    for stock, gone in (lack or {}).items():
        ix = ix[~((ix["stock_id"] == stock) & ix["date_id"].isin(gone))]
    ix = ix.reset_index(drop=True)
    ix["wap"] = 1 + np.random.default_rng(0).normal(0, 0.01, len(ix))
    if dates:
        ix.insert(0, "date", pd.bdate_range("2024-01-01", periods=days).to_numpy()[ix.pop("date_id")])
    return ix


LACK = {1: range(10), 3: [5, 6, 20], 4: range(35, 40)}


def found(df):
    return [i for i in run_checks(df) if i.check == "Missing dates by identifier"]


@pytest.mark.parametrize("dates", [False, True])
def test_unequal_days_are_a_decision(dates):
    issue, = found(panel(lack=LACK, dates=dates))
    assert issue.priority == "decide" and issue.count == 18 and issue.columns == ["stock_id", "date" if dates else "date_id"]
    assert "3 of 6" in issue.message and "1 starts late" in issue.message and "1 ends early" in issue.message and "1 has gaps" in issue.message
    table = issue.details.set_index("stock_id")
    assert table["days"].to_dict() == {1: 30, 3: 37, 4: 35} and table["missing"].to_dict() == {1: 10, 3: 3, 4: 5}


def run(code, df):
    out = io.StringIO()
    scope = {"df": df.copy()}
    with contextlib.redirect_stdout(out):
        exec("import numpy as np\nimport pandas as pd\n" + code, scope)
    return scope["df"], out.getvalue()


@pytest.mark.parametrize("dates", [False, True])
def test_the_code_counts_shows_and_offers_to_remove(dates):
    df = panel(lack=LACK, dates=dates)
    d, _ = check_all(df)
    code = next(i.code for i in d._issues() if i.check == "Missing dates by identifier")
    same, shown = run(code, df)
    assert len(same) == len(df)  # nothing is removed until a line is switched on
    assert "[5, 6, 20]" in shown if not dates else "2024-01-08" in shown
    sizes = {}
    for choice in options(code):
        kept, _ = run(code + "\n" + choice, df)
        sizes[choice] = (kept["stock_id"].nunique(), kept["date" if dates else "date_id"].nunique())
    assert (3, 40) in sizes.values()  # only the complete stocks
    assert (6, 24) in sizes.values()  # only the days that all have
    assert "survive" in code


def test_equal_days_say_so_and_give_the_code_to_check():
    issue, = found(panel())
    assert issue.priority == "just know" and issue.label == "Same dates for every identifier" and "All 6" in issue.message and "40" in issue.message
    d = qde.explore(panel(), quiet=True)
    assert "All have the same 40" in d.report() and "nunique()" in d.fixes()


def test_a_day_number_is_not_an_identifier():
    assert find_entity_columns(panel()) == ["stock_id"]


def test_purchases_and_plain_ids_are_not_compared():
    rng = np.random.default_rng(2)
    shop = pd.DataFrame({"customer_id": rng.integers(0, 300, 2_000), "date": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, 2_000), unit="D"),
                         "amount": rng.gamma(2, 20, 2_000)})
    assert found(shop) == []  # nobody buys every day
    people = pd.DataFrame({"team_id": rng.integers(0, 5, 500), "day_of_week": rng.integers(0, 7, 500), "x": rng.normal(size=500)})
    assert found(people) == []
    single = pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=100), "x": rng.normal(size=100)})
    assert found(single) == []


def test_days_table():
    d = qde.explore(panel(lack=LACK), quiet=True)
    table = d.days().set_index("stock_id")
    assert len(table) == 6 and table.loc[0, "missing"] == 0 and table.index[0] == 1  # the worst first
    assert table.loc[3, "missing days"] == "5, 6, 20"
    assert len(qde.explore(panel(lack=LACK, dates=True), quiet=True).days(by="stock_id", date="date")) == 6
    with pytest.raises(qde.OperationError):
        qde.explore(pd.DataFrame({"x": [1, 2, 3]}), quiet=True).days()


def test_other_names_other_periods():
    """No word like id or date is needed for the identifier, and years or weeks work like days."""
    rows = [(shop, week, k) for week in range(1, 31) for shop in ("North", "South", "Mall", "Pier") for k in range(1) if not (shop == "Pier" and week > 26)]
    issue, = found(pd.DataFrame(rows, columns=["branch", "week", "k"]).assign(sales=np.arange(len(rows)) * 1.5))
    assert issue.columns == ["branch", "week"] and issue.count == 4
    years = pd.DataFrame([(c, y) for y in range(2000, 2012) for c in ("FR", "DE", "ES") if (c, y) != ("ES", 2005)], columns=["country", "year"]).assign(gdp=lambda x: x.index * 1.0)
    issue, = found(years)
    assert issue.columns == ["country", "year"] and "2005" in issue.details["missing days"][0]


def test_a_sector_is_not_compared_when_the_stock_is():
    df = panel(lack=LACK)
    df["sector_id"] = df["stock_id"] % 2
    assert [i.columns[0] for i in found(df)] == ["stock_id"]


def test_missing_moments_within_a_day_and_skipped_numbers():
    df = panel().drop(index=[100, 101])
    df = df[df["date_id"] != 17]
    issue, = found(df)
    assert issue.priority == "decide" and "3 rows per date" in issue.message and "2 of 234 have fewer" in issue.message and "17" in issue.message
    assert "rows[rows != 3]" in qde.explore(df, quiet=True).fixes()


def test_the_report_shows_the_days(tmp_path):
    from qde import pdf

    d = qde.explore(panel(lack=LACK), quiet=True)
    text = d.report()
    assert "Missing dates by identifier" in text and "3 of them lack some of the 40 dates" in " ".join(text.split()) and "Each row is identified by" in text
    drawn = [t for page in pdf.day_pages(text._data) for t in (page.title, *page.texts)]
    assert "3 of 6 stock_id values lack dates" in drawn and any("5, 6, 20" in t for t in drawn)
    assert text.to_pdf(tmp_path / "r.pdf").stat().st_size > 5_000
    assert d.missing("days") is not None
    with pytest.raises(qde.OperationError):
        qde.explore(pd.DataFrame({"x": [1, 2, 3]}), quiet=True).missing("days")


def test_the_chart_never_hides_a_single_missing_day():
    from qde.basic import GONE, days_map

    fig = days_map(panel(stocks=3, days=2_000, per_day=1, lack={1: [1234]}), "stock_id", "date_id")
    from matplotlib.colors import to_hex

    marks = [p for p in fig.axes[0].patches if to_hex(p.get_facecolor()) == GONE]
    assert len(marks) == 1 and marks[0].get_x() == 1234 and marks[0].get_width() >= 8


@pytest.mark.parametrize("dates", [False, True])
def test_the_chart_comes_with_code_that_draws_it(dates, tmp_path, monkeypatch, capsys):
    import matplotlib

    from qde import pdf

    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)
    df = panel(lack=LACK, dates=dates)
    d = qde.explore(df)
    drawn = [i.text for page in pdf.day_pages(d.report()._data) for i in page.items if i.mono]
    capsys.readouterr()
    d.missing("days")
    shown = capsys.readouterr().out
    code = "\n".join(drawn)
    assert "3 of 6 stock_id values lack dates" in " ".join(t for p in pdf.day_pages(d.report()._data) for t in p.texts)
    assert drawn[-1] in shown and max(map(len, drawn)) <= 125
    scope = {"df": df.copy()}
    exec(code, scope)
    assert (tmp_path / "missing_dates.png").stat().st_size > 10_000 and scope["lacks"].tolist() == [10, 5, 3, 0, 0, 0]


def test_the_missing_plot_is_black_and_white():
    df = pd.DataFrame({"a": [1.0, None, 3] * 20, "b": range(60)})
    ax = next(a for a in qde.explore(df, quiet=True).missing().axes if a.images)
    colours = np.unique(np.asarray(ax.images[0].get_array()).reshape(-1, np.asarray(ax.images[0].get_array()).shape[-1])[:, :3], axis=0)
    assert {tuple(c) for c in colours.tolist()} <= {(0, 0, 0), (1, 1, 1)}


def test_active_users_and_loose_flags_are_not_compared():
    rng = np.random.default_rng(5)
    users = pd.DataFrame({"user_id": np.repeat(range(100), 28), "time_played": np.tile(pd.date_range("2024-01-01", periods=28), 100)})
    users = users[rng.random(len(users)) < 0.7]
    assert found(users) == []
    series = pd.DataFrame({"ts": pd.date_range("2024-01-01", periods=240, freq="h"), "flag": rng.choice(list("ABCD"), 240), "x": rng.normal(size=240)})
    assert found(series) == []


def test_many_late_listings_are_still_found():
    issue, = found(panel(stocks=8, lack={k: range(3 * k) for k in range(1, 6)}))
    assert issue.count == 45 and "5 start late" in issue.message
