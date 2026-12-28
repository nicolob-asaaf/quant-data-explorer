"""Every finding comes with pandas code, and every line of that code runs."""

import ast
import contextlib
import importlib.util
import io
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import qde
from qde import fixes, pdf

spec = importlib.util.spec_from_file_location("stress", Path(__file__).parent.parent / "scripts" / "stress_test.py")
CASES = {}
if spec and spec.loader:
    import sys

    stress = sys.modules["stress"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stress)
    CASES = {c.name: c.df for c in stress.cases(big_table=False)}


def execute(code, scope):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(code, scope)
    return scope


def options(code):
    """The commented lines that are code, joined when one statement covers several lines."""
    out, held = [], ""
    for line in code.split("\n"):
        text = line[2:] if line.startswith("# ") else ""
        if not held and not re.match(r"[a-z_]+(\[.*\])? = |del ", text):
            continue
        held = f"{held}\n{text}" if held else text
        with contextlib.suppress(SyntaxError):
            ast.parse(held)
            out.append(held)
            held = ""
    assert not held, held
    return out


def check_all(df, target=None):
    d = qde.explore(df, target=target, quiet=True)
    issues = d._issues()
    for issue in issues:
        assert issue.code or issue.check in ("Many columns", "Check failed"), issue.check
        assert "No code could be prepared" not in issue.code, (issue.check, issue.code)
    whole = d.fixes()
    result = execute(whole, {"df": df.copy()})["df"]
    for n, issue in enumerate(issues):
        if issue.check == "Publication delay":  # joins a second table
            ast.parse("\n".join(options(issue.code)))
            continue
        before = [i.code for m, i in fixes.in_order(issues)][:[m for m, _ in fixes.in_order(issues)].index(n)] if issue.code else []
        found, base = options(issue.code), "\n".join([fixes.HEADER, *before, issue.code])
        for k, choice in enumerate(found):
            try:
                execute(base + "\n" + choice, {"df": df.copy()})
            except NameError:  # a step that builds on the one before
                execute(base + "\n" + "\n".join(found[:k + 1]), {"df": df.copy()})
    return d, result


@pytest.mark.parametrize("name", CASES)
def test_every_line_runs(name):
    d, result = check_all(CASES[name])
    after = qde.explore(result, quiet=True)
    certain = {"Rows that are not data", "Dates stored as text", "Inconsistent formatting", "Empty columns", "Duplicated columns", "Inconsistent date formats"}
    left = {i.label for i in after._issues() if i.priority == "fix"}
    assert not left & certain & {i.label for i in d._issues()}


def test_loans_with_a_target():
    n = 300
    rng = np.random.default_rng(3)
    y = np.arange(n) % 4 == 0
    df = pd.DataFrame({"id": [str(10_000 + i) for i in range(n)], "issue_d": ["Dec-2015", "Jan-2016", "Feb-2016"] * 100, "term": [" 36 months", " 60 months"] * 150,
                       "dti": np.where(np.arange(n) % 60 == 1, 999, rng.normal(18, 4, n)), "recoveries": np.where(y, 500.0 + rng.normal(size=n), 0),
                       "home": np.where(np.arange(n) % 7 == 0, None, "RENT"), "bad": y.astype(float)})
    df.loc[n, "id"] = "Total amount funded in policy code 1: 2087217200"
    d, result = check_all(df, "bad")
    assert len(result) == n and pd.api.types.is_datetime64_any_dtype(result["issue_d"]) and result["term"].iloc[0] == "36 months"
    assert (result["dti"] == 999).sum() == 5 and result["home"].isna().sum() == df["home"].isna().sum() - 1  # choices stay the user's
    assert "# df['dti'] = df['dti'].mask(" in d.fixes()


def test_impossible_values_say_which_rows():
    df = pd.DataFrame({"volume": [5.0, 7, 9, -4] + [6.0] * 40, "high": [2.0] * 43 + [1], "low": [1.5] * 44, "age": [200] + [30] * 43, "bid": 1.0, "ask": [2.0] * 44})
    d, result = check_all(df)
    code = d.fixes()
    assert "(df['volume'] < 0)" in code and "df['high'] < df['low']" in code and "(df['age'] > 120)" in code
    pd.testing.assert_frame_equal(result[["volume", "high", "age"]], df[["volume", "high", "age"]])


def test_names_and_values_are_only_quoted_text():
    evil = "x'] ; raise SystemExit #\nimport os"
    df = pd.DataFrame({evil: ["a", "A ", "a", "b"] * 20, "it's \"n\"": [1.0, None, 3, 4] * 20, "q": ["1", "2", "3", "');raise SystemExit#"] * 20})
    check_all(df)


def test_clean_data_needs_no_code():
    d = qde.explore(pd.DataFrame({"x": np.random.default_rng(0).normal(size=100)}), quiet=True)
    code = d.fixes()
    assert "[0]" not in code
    execute(code, {"df": d.df})


def test_the_pdf_prints_the_same_lines():
    df = pd.DataFrame({"issue_d": ["Dec-2015", "Jan-2016"] * 40, "team": ["Red", "red ", "Blue", "Green"] * 20, "x": [1.0, None] * 40})
    d = qde.explore(df, quiet=True)
    data = d.report()._data
    laid = pdf.code_pages(data)
    drawn = [i.text for page in laid for i in page.items if i.mono]
    assert all(line in drawn for issue in d._issues() for line in issue.code.split("\n"))
    assert all(right <= limit + 0.5 for page in laid for right, limit in page.extents) and all(p.lowest >= p.bottom - 1 for p in laid)
    joined = "\n".join(line.lstrip() for line in drawn)  # viewers may lose the indentation when copying
    assert pd.api.types.is_datetime64_any_dtype(execute(joined, {"df": df.copy()})["df"]["issue_d"])
    assert not pdf.code_pages(qde.explore(pd.DataFrame({"x": np.random.default_rng(0).normal(size=100)}), quiet=True).report()._data)


def test_code_is_written_to_a_file_and_shown_per_finding(tmp_path, capsys):
    d = qde.explore(pd.DataFrame({"issue_d": ["Dec-2015", "Jan-2016"] * 40, "x": range(80)}))
    text = d.fixes(tmp_path / "fixes.py")
    assert (tmp_path / "fixes.py").read_text(encoding="utf-8") == text and "code" in d.issues()
    capsys.readouterr()
    d.rows(0)
    assert "pd.to_datetime(df['issue_d'], format='%b-%Y')" in capsys.readouterr().out


def test_long_lists_are_folded_and_stay_valid():
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(50, 90))).add_prefix("a_rather_long_column_name_").mask(np.random.default_rng(1).random((50, 90)) < 0.1)
    d, _ = check_all(df)
    assert max(map(len, d.fixes().split("\n"))) <= fixes.LINE
