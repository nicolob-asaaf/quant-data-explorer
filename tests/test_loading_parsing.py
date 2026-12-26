import io

import numpy as np
import pandas as pd
import pytest

from qde import loading
from qde.parsing import as_datetime, infer_text_type, numeric_date_kind, parse_boolean, parse_datetime, parse_numeric


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_delimiters_are_detected(sep):
    raw = "\n".join(sep.join(r) for r in [["a", "b", "c"], ["1", "x", "2.5"], ["2", "y", "3.5"]]).encode()
    df = loading.load_file(raw, "t.csv")[0].df
    assert df.shape == (2, 3) and df["c"].sum() == 6


def test_leading_zeros_are_kept():
    t = loading.load_file(b"code,x\n00123,1\n04567,2\n", "t.csv")[0]
    assert t.df["code"].tolist() == ["00123", "04567"] and any("leading zeros" in n for n in t.notes)


def test_non_utf8_malformed_repeated_and_shifted_files_are_reported():
    assert loading.load_file("name;x\nMünchen;1\nKöln;2\n".encode("cp1252"), "t.csv")[0].df["name"][0] == "München"
    bad = loading.load_file(b"a,b\n1,2\n3,4,5\n6,7\n", "t.csv")[0]
    assert len(bad.df) == 2 and any("1 malformed" in n for n in bad.notes)
    rep = loading.load_file(b"a,a\n1,2\n", "t.csv")[0]
    assert list(rep.df.columns) == ["a", "a.1"] and any("repeated" in n for n in rep.notes)
    shifted = loading.load_file(b"a,b\n1,2,3\n4,5,6\n", "t.csv")[0]
    assert shifted.df.shape == (2, 3) and any("more fields" in n for n in shifted.notes)
    trailing = loading.load_file(b"a,b\n1,2,\n4,5,\n", "t.csv")[0]
    assert trailing.df["a"].tolist() == [1, 4] and trailing.df.shape == (2, 2)


def test_excel_sheets_and_parquet_index():
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as w:
        pd.DataFrame({"a": [1]}).to_excel(w, sheet_name="one", index=False)
        pd.DataFrame({"b": [2]}).to_excel(w, sheet_name="two", index=False)
    assert [t.name for t in loading.load_file(buffer.getvalue(), "wb.xlsx")] == ["wb · one", "wb · two"]
    buffer = io.BytesIO()
    pd.DataFrame({"x": [1, 2]}, index=pd.Index([5, 6], name="id")).to_parquet(buffer)
    assert list(loading.load_file(buffer.getvalue(), "t.parquet")[0].df.columns) == ["id", "x"]


@pytest.mark.parametrize("raw,name", [(b"", "t.csv"), (b"junk", "t.parquet"), (b"junk", "t.xlsx"), (b"x", "t.json")])
def test_unusable_files_raise_a_readable_error(raw, name):
    with pytest.raises(loading.LoadError):
        loading.load_file(raw, name)


def test_exports_round_trip(dirty):
    for maker, name in ((loading.to_csv_bytes, "o.csv"), (loading.to_parquet_bytes, "o.parquet"), (loading.to_excel_bytes, "o.xlsx")):
        assert loading.load_file(maker(dirty), name)[0].df.shape == dirty.shape
    loading.to_parquet_bytes(pd.DataFrame({"m": [1, "a", None]}))  # mixed types must not fail


@pytest.mark.parametrize("text,value", [
    ("1,234.5", 1234.5), ("$1,200", 1200), ("(35.5)", -35.5), ("-7", -7), ("1e3", 1000), ("€ 12.50", 12.5), (".5", 0.5)])
def test_numbers(text, value):
    assert parse_numeric(pd.Series([text])).values.iloc[0] == value


def test_number_conventions():
    eu = parse_numeric(pd.Series(["1.234,5", "2,75", "3"]))
    assert eu.decimal_comma and eu.values.tolist() == [1234.5, 2.75, 3]
    assert parse_numeric(pd.Series(["12%", "50%"])).values.tolist() == [0.12, 0.5]
    assert not parse_numeric(pd.Series(["12%", "50"])).clean
    p = parse_numeric(pd.Series(["1", "abc", "-", None]))
    assert p.n_failed == 1 and p.failed == ["abc"] and p.values.isna().sum() == 3
    assert not parse_numeric(pd.Series(["007"])).clean


def test_dates():
    p = parse_datetime(pd.Series(["2024-01-02", "25/03/2024", "03/04/2024", "5 Jan 2024", "20240131"]))
    assert p.clean and p.dayfirst and p.values.iloc[2] == pd.Timestamp("2024-04-03") and len(p.formats) == 4
    assert parse_datetime(pd.Series(["03/04/2024", "05/06/2024"])).ambiguous
    assert parse_datetime(pd.Series(["25/03/2024", "03/25/2024"])).conflict
    assert parse_datetime(pd.Series(["2024-02-30", "2024-02-01"])).n_failed == 1
    zoned = parse_datetime(pd.Series(["2024-01-01T10:00:00+02:00"]))
    assert zoned.values.iloc[0] == pd.Timestamp("2024-01-01 08:00")


def test_numeric_timestamps():
    assert numeric_date_kind(pd.Series([20240101, 20240215]), "date") == "YYYYMMDD"
    assert numeric_date_kind(pd.Series([1_700_000_000_000, 1_700_000_060_000]), "ts") == "ms"
    assert numeric_date_kind(pd.Series([1_700_000_000]), "volume") is None
    s = pd.Series([20240101, 20240215], name="date")
    assert as_datetime(s).iloc[1] == pd.Timestamp("2024-02-15")


def test_booleans_and_inference():
    assert parse_boolean(pd.Series(["Yes", "no", "YES"])).tolist() == [True, False, True]
    assert parse_boolean(pd.Series(["yes", "maybe"])) is None
    assert infer_text_type(pd.Series(["AAPL", "MSFT"])) is None
    assert infer_text_type(pd.Series([None, None], dtype=object)) is None
    assert infer_text_type(pd.Series(["1.5", "2", "x"] * 10 + ["3"] * 50)) == "numeric"
    assert np.isfinite(parse_numeric(pd.Series(["1", "2"])).rate)
