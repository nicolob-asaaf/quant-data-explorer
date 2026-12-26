"""Item 7: a script that anyone with pandas can run and explain."""

import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import qde

ROOT = Path(__file__).resolve().parent.parent


def replay(d, tmp_path, **scope):
    path = tmp_path / "steps.py"
    text = d.script(path, plain=True)
    assert "qde" not in text and path.read_text(encoding="utf-8") == text
    exec(compile(text.replace("df.to_csv(", "df.head(0).to_csv(").replace('"cleaned.csv"', repr(str(tmp_path / "o.csv"))), "steps", "exec"), scope)
    pd.testing.assert_frame_equal(scope["df"], d.df)
    return text


def test_full_cleaning_of_the_sample(tmp_path):
    d = qde.load(ROOT / "sample_data" / "prices_dirty.csv", quiet=True)
    d.clean().replace("volume", {-999: None}).remove("volume < 0").drop("close_copy").fix_units("close")
    d.fill("close", "forward fill", by="ticker", order="date").outliers("volume", "cap", by="ticker").outliers("open", "flag")
    d.create("range", "(high - low) / close").transform("close", "% change from previous", by="ticker", order="date").sort(["ticker", "date"])
    text = replay(d, tmp_path)
    steps = [ln for ln in text.splitlines() if ln[:3].strip("# ")[:1].isdigit()]
    assert len(steps) == len(d.log) and all(len(ln) < 160 for ln in steps)


def test_it_runs_alone_in_a_new_process(tmp_path):
    d = qde.load(ROOT / "sample_data" / "prices_dirty.csv", quiet=True).clean()
    d.script(tmp_path / "steps.py", plain=True)
    run = subprocess.run([sys.executable, "-I", "steps.py"], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert len(pd.read_csv(tmp_path / "cleaned.csv")) == len(d)


CSV = {
    "european": "Datum;Kurs;Menge\n31.01.2024;1.234,50;1.000.000\n01.02.2024;99,10;2.000.000\n02.02.2024;(5,25);-\n",
    "titles": "Report\nMade by A\n\ndate,x\n2024-01-01,1\n2024-01-02,2\n2024-01-03,3\n",
    "no names": "2024-01-01,1.5,7\n2024-01-02,2.5,8\n2024-01-03,3.5,9\n",
    "text": "id,when,ok,pay,share\n001,2024-01-02,yes,\"$1,200\",5%\n002, 03/02/2024,No,$35,7.5%\n003,25/12/2023 ,YES,($7),n/a\n",
    "zones": "ts,v\n2024-01-01T10:00:00+02:00, a  b\n2024-07-01T10:00:00+01:00,A b\n2024-07-02T10:00:00Z,a b\n",
    "names": "when,q\n5 Jan 2024,2020Q1\n6 Feb 2024,2020Q2\n7 Mar 2024,2020Q3\n",
    "bad": "n,d\n1,2024-01-01\noops,2024-02-30\n3,2024-01-03\n4,2024-01-04\n5,2024-01-05\n6,2024-01-06\n",
    "shifted": "a,b\n1,2,3\n4,5,6\n7,8,9\n",
}


@pytest.mark.parametrize("name", CSV)
def test_odd_files(name, tmp_path):
    path = tmp_path / "in.csv"
    path.write_text(CSV[name], encoding="utf-8")
    d = qde.load(path, quiet=True).clean()
    if name == "bad":
        d.convert("n", "number").convert("d", "datetime")
    replay(d, tmp_path)


def test_excel_json_parquet_and_dataframes(tmp_path):
    cols = pd.MultiIndex.from_product([["A", "B"], ["open", "close"]])
    pd.DataFrame(np.arange(40.0).reshape(10, 4), columns=cols, index=pd.bdate_range("2024-01-01", periods=10)).to_excel(tmp_path / "x.xlsx")
    (tmp_path / "r.json").write_text(json.dumps([{"id": 1, "u": {"n": " a"}, "t": [1]}, {"id": 2, "u": {"n": "b"}, "t": [2]}]))
    (tmp_path / "l.jsonl").write_text('{"id": 1}\n{"id": 2}\n')
    pd.DataFrame({"x": [1, 2]}, index=pd.Index([5, 6], name="k")).to_parquet(tmp_path / "p.parquet")
    for name in ("x.xlsx", "r.json", "l.jsonl", "p.parquet"):
        replay(qde.load(tmp_path / name, quiet=True).clean(), tmp_path)
    mine = pd.DataFrame({"day": [20240101, 20240102], "ts": [1_700_000_000, 1_700_000_060], "date": [45_292, 45_293], "x": ["1", "2"]})
    d = qde.explore(mine, quiet=True).clean().convert("day", "datetime").convert("ts", "datetime").convert("date", "datetime")
    assert "YOUR_FILE" in d.script(plain=True) or "your DataFrame" in d.script(plain=True)
    replay(d, tmp_path, df=mine.copy())


def test_text_from_the_data_cannot_become_code(tmp_path):
    nasty = 'x"\nimport os; os.abort()\n#'
    df = pd.DataFrame({nasty: [" a", "a", "A "] * 5, "b": ["'''\nraise SystemExit", "ok", "OK"] * 5})
    d = qde.explore(df, quiet=True).clean()
    replay(d, tmp_path, df=df.copy())
    scope = {"df": df.copy()}
    body = d.script()
    assert not any(ln.startswith(("import os", "raise")) for ln in body.splitlines())
    assert scope


def test_bytes_encoding(tmp_path):
    (tmp_path / "c.csv").write_bytes("name;x\nMünchen;1\nKöln;2\n".encode("cp1252"))
    replay(qde.load(tmp_path / "c.csv", quiet=True), tmp_path)
    assert io
