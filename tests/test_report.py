"""Item 8, and the rules every finding has to follow."""

import numpy as np
import pandas as pd
import pytest

import qde
from qde import quality
from qde.quality import ERROR, INFO, REVIEW, issues_table, run_checks

RNG = np.random.default_rng(8)
HEADINGS = ["WHAT ONE ROW IS", "WHAT IS WRONG", "WHAT WAS CHANGED", "WHAT YOU STILL HAVE TO DECIDE", "WHAT WAS NOT CHECKED"]


def test_one_page_in_order(dirty, capsys):
    d = qde.explore(dirty)
    d.clean()
    capsys.readouterr()
    text = d.report()
    assert capsys.readouterr().out.strip() == text.strip()
    assert [text.index(h) for h in HEADINGS] == sorted(text.index(h) for h in HEADINGS)
    assert len(text.splitlines()) <= 60 and max(map(len, text.splitlines())) <= 110
    assert "ticker + date" in text and "5 change" in text and "`" not in text


def test_it_admits_what_was_not_checked():
    text = qde.explore(pd.DataFrame({"x": RNG.normal(size=50), "y": RNG.normal(size=50)}), quiet=True).report()
    rest = text[text.index(HEADINGS[-1]):]
    assert "no date column" in rest.lower() and "d.leaks" in rest and "source" in rest


def test_it_writes_a_file(dirty, tmp_path):
    text = qde.explore(dirty, quiet=True).report(tmp_path / "r.txt")
    assert (tmp_path / "r.txt").read_text(encoding="utf-8").strip() == text.strip()


def test_a_failing_check_does_not_stop_the_others(dirty, monkeypatch):
    def broken(ctx):
        raise RuntimeError("boom")

    broken.__name__ = "check_outliers"
    checks = [broken if c.__name__ == "check_outliers" else c for c in quality.CHECKS]
    monkeypatch.setattr(quality, "CHECKS", checks)
    found = run_checks(dirty)
    failed = [i for i in found if i.check == "Check failed"]
    assert len(failed) == 1 and "outliers" in failed[0].message and "boom" in failed[0].message and len(found) > 8
    text = qde.explore(dirty, quiet=True).report()
    assert "outliers" in text[text.index(HEADINGS[-1]):] and "failed" in text


def test_every_finding_is_complete(dirty):
    n = 300
    odd = pd.DataFrame({"id": range(n), "empty": np.nan, "one": 1, "g": RNG.choice(["Tech", "tech ", "none"], n), "v": RNG.lognormal(0, 2, n),
                        "num": ["1"] * (n - 1) + ["x"], "when": ["03/04/2024"] * n})
    for df in (dirty, odd):
        table = issues_table(run_checks(df), len(df))
        for col in ("explanation", "examples", "why it matters", "recommended treatment"):
            assert (table[col].astype(str).str.len() > 2).all(), (col, table.loc[table[col].astype(str).str.len() <= 2, "problem"].tolist())
        assert table["observations"].notna().all()


def clean_sets():
    n = 1_000
    days = pd.bdate_range("2023-01-02", periods=250)
    px = pd.concat([pd.DataFrame({"date": days, "ticker": t, "close": 50 * np.exp(np.cumsum(RNG.normal(0, 0.01, 250))),
                                  "volume": RNG.lognormal(12, 0.4, 250).round()}) for t in "ABCD"], ignore_index=True)
    credit = pd.DataFrame({"loan_id": range(n), "age": RNG.integers(18, 80, n), "income": RNG.normal(3000, 600, n).round(), "rate": RNG.uniform(1, 9, n).round(2),
                           "default": RNG.choice(["yes", "no"], n, p=[0.1, 0.9])})
    energy = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=n, freq="h"), "load": 50 + 10 * np.sin(np.arange(n) / 24 * 6.28) + RNG.normal(size=n)})
    macro = pd.DataFrame({"month": pd.date_range("2000-01-01", periods=240, freq="MS"), "cpi": np.cumsum(RNG.normal(0.2, 0.1, 240)) + 100})
    return {"prices": px, "credit": credit, "energy": energy, "macro": macro, "features": pd.DataFrame(RNG.normal(size=(n, 10))).add_prefix("x")}


@pytest.mark.parametrize("name", ["prices", "credit", "energy", "macro", "features"])
@pytest.mark.parametrize("as_csv", [False, True])
def test_clean_data_has_no_serious_warnings(name, as_csv, tmp_path):
    df = clean_sets()[name]
    if as_csv:
        df.to_csv(tmp_path / "c.csv", index=False)
        df = qde.load(tmp_path / "c.csv", quiet=True).df
    serious = [(i.severity, i.check, i.columns) for i in run_checks(df) if i.severity != INFO]
    assert serious == [], serious
    assert ERROR != REVIEW
