"""Files that look nothing like a tidy price table. Each case broke, or misled, an earlier version."""

import gzip
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import qde
from qde.loading import LoadError, load_file
from qde.quality import run_checks, summarize

RNG = np.random.default_rng(0)


def table(text, name="t.csv", **kw):
    t = load_file(text if isinstance(text, bytes) else text.encode(), name, **kw)[0]
    return t.df, " ".join(t.notes)


def test_titles_above_the_table_and_totals_below():
    body = "\n".join(f"2024-01-{i:02},{i}.5,{i * 2}" for i in range(1, 29))
    df, notes = table(f"Daily report\nCreated by desk 7\n\nDate,Rate,Qty\n{body}\nTotal,406,812\n")
    assert list(df.columns) == ["Date", "Rate", "Qty"] and len(df) == 29 and "Skipped 3" in notes
    found = [i for i in run_checks(df) if i.check == "Summary rows"]
    assert found and found[0].rows.tolist() == [28]


@pytest.mark.parametrize("row", ["2024-01-0{i},10{i}.5,7", "34200.0{i},1,1190{i},100,-1", "0.{i}1,-1.{i}2,3.{i}"])
def test_files_without_column_names(row):
    text = "\n".join(row.replace("{i}", str(i)) for i in range(1, 9))
    df, notes = table(text)
    assert len(df) == 8 and df.columns[0] == "col_0" and "looks like data" in notes
    assert len(table(text, header_row=0)[0]) == 7


@pytest.mark.parametrize("header", ["date,2019,2020,2021", ",0,1,2", "a,b,c,d", "strike,100,105,110", "10,20,30,40"])
def test_real_names_are_not_mistaken_for_data(header):
    df, _ = table(header + "\n" + "\n".join(f"{i},{i * 1.5},{i * 2.5},{i * 3.7}" for i in range(6)))
    assert len(df) == 6 and "col_0" not in df


def test_all_text_table_keeps_its_header():
    assert list(table("name,city\nAnn,Rome\nBob,Oslo\nCy,Bonn\n")[0].columns) == ["name", "city"]


def test_formats():
    csv = b"a,b\n1,x\n2,y\n"
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as z:
        z.writestr("inner.csv", csv)
    assert table(gzip.compress(csv), "t.csv.gz")[0].shape == table(packed.getvalue(), "t.zip")[0].shape == (2, 2)
    assert table("day  temp\n1   20\n2   21\n3   19\n", "t.txt")[0].shape == (3, 2)
    assert table(csv, "export.weird")[0].shape == (2, 2)
    records = [{"id": 1, "user": {"name": "a"}}, {"id": 2, "user": {"name": "b"}}]
    lines = "\n".join(map(json.dumps, records))
    for text, name in ((json.dumps(records), "t.json"), (lines, "t.jsonl"), (json.dumps({"meta": 1, "rows": records}), "t.json")):
        assert list(table(text, name)[0].columns) == ["id", "user.name"]
    assert table('{"a":[1,2],"b":[3,4]}', "t.json")[0].shape == (2, 2)
    feather = io.BytesIO()
    pd.DataFrame({"a": [1]}).to_feather(feather)
    assert table(feather.getvalue(), "t.feather")[0].shape == (1, 1)
    for raw, name in ((b"\x80\x04", "t.pkl"), (b"x", "t.xls"), (b"\x00\x01\x00\x02" * 50, "t.bin"), (b"{oops", "t.json"), (b"x", "t.gz")):
        with pytest.raises(LoadError):
            load_file(raw, name)


def test_two_rows_of_names_in_excel():
    cols = pd.MultiIndex.from_product([["AAA", "BBB"], ["open", "close"]])
    buffer = io.BytesIO()
    pd.DataFrame(RNG.normal(size=(20, 4)), columns=cols, index=pd.bdate_range("2024-01-01", periods=20)).to_excel(buffer)
    df = load_file(buffer.getvalue(), "t.xlsx")[0].df
    assert "AAA_close" in df and pd.api.types.is_float_dtype(df["BBB_open"])


def test_nines_mean_missing():
    income = pd.Series(RNG.integers(50, 900, 500))
    income[:20] = 99_999_999
    issues = run_checks(pd.DataFrame({"income": income, "score": RNG.integers(1, 100, 500)}))
    hit = [i for i in issues if i.check == "Placeholder for missing"]
    assert [i.columns for i in hit] == [["income"]] and hit[0].count == 20 and hit[0].examples == "99999999"


def test_none_as_a_real_category_survives_safe_cleaning():
    df = pd.DataFrame({"other_debtors": ["none"] * 90 + ["guarantor"] * 10})
    assert qde.explore(df, quiet=True).clean().df["other_debtors"].eq("none").sum() == 90
    _, notes = table("id,plan\n" + "\n".join(f"{i},{'None' if i % 2 else 'gold'}" for i in range(20)))
    assert "'None' was read as missing in plan" in notes


def test_wide_tables_stay_short_and_fast():
    df = pd.DataFrame(RNG.standard_t(3, (300, 120)), columns=[f"s{i}" for i in range(120)])
    assert len(run_checks(df)) > 50 and len(summarize(run_checks(df))) <= 10
    huge = pd.DataFrame(RNG.normal(size=(40, 3_000)), columns=[f"s{i}" for i in range(3_000)])
    d = qde.explore(huge, quiet=True)
    assert "transposed" in " ".join(__import__("qde.profiling").profiling.overview(huge).sentences)
    assert any(d.issues()["problem"] == "Many columns")


def test_transpose():
    t = qde.explore(pd.DataFrame({"name": ["px", "qty"], "2024-01-01": [1.5, 2], "2024-01-02": [1.6, 3]}), quiet=True).transpose()
    assert t.columns == ["field", "px", "qty"] and t.df["qty"].tolist() == [2, 3]


def test_grid_data_key_and_periods():
    grid = pd.DataFrame([(e, k, c, RNG.normal()) for e in ("2025-01-17", "2025-02-21") for k in range(90, 111, 5) for c in "CP"],
                        columns=["expiry", "strike", "cp_flag", "iv"])
    assert set(qde.profiling.find_key(grid)) == {"expiry", "strike", "cp_flag"}
    df = pd.DataFrame({"month": pd.period_range("1965-01", periods=120, freq="M").astype(str), "x": range(120)})
    d = qde.explore(df, quiet=True)
    assert d.time().frequency == "monthly" and "Impossible values" not in set(d.issues()["problem"])


def test_order_book_levels_and_event_time():
    n = 2_000
    ts = 1_700_000_000_000_000_000 + np.cumsum(RNG.choice([1, 1, 1, 2, 5], n)) * 100_000_000
    book = pd.DataFrame({"ts_ns": ts, "bid_px_1": 100.0, "ask_px_1": 100.1, "bid_sz_1": 500, "ask_sz_1": 1})
    book.loc[:4, "bid_px_1"] = 101
    issues = run_checks(book)
    assert [i.count for i in issues if i.check == "Impossible values"] == [5]  # sizes are not compared
    assert not [i for i in issues if i.check == "Missing time intervals"]  # quiet moments are not gaps


def test_daily_pause_and_excel_dates():
    days = pd.date_range("2024-01-01", periods=20)
    half_hours = pd.DatetimeIndex([d + pd.Timedelta(minutes=30 * k) for d in days for k in [0, *range(17, 48)]])
    r = qde.explore(pd.DataFrame({"time": half_hours, "x": 1.0}), quiet=True).time()
    assert len(r.gaps) == 20 and r.unexplained.empty
    s = pd.DataFrame({"date": range(45_292, 45_322), "x": 1.0})
    assert qde.explore(s, quiet=True).time().start == pd.Timestamp("2024-01-01")
