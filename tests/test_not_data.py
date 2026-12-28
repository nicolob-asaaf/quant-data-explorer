"""Change 3: footers and totals between the data."""

import numpy as np
import pandas as pd

import qde
from qde.quality import run_checks


def loans(footers=("Total amount funded in policy code 1: 2087217200", "Total amount funded in policy code 2: 662815446")):
    n = 400
    df = pd.DataFrame({"id": [str(1_000 + i) for i in range(n)], "amount": [1000.0 + i for i in range(n)], "rate": [5.0, 6.5, 7.25, 9.0] * 100,
                       "grade": ["A", "B", "C", "D"] * 100})
    extra = pd.DataFrame({"id": list(footers)})
    return pd.concat([df.iloc[:200], extra.iloc[:1], df.iloc[200:], extra.iloc[1:]], ignore_index=True)


def test_footers_are_one_finding_and_nothing_else():
    issues = run_checks(loans())
    issue, = [i for i in issues if i.check == "Summary rows"]
    assert issue.count == 2 and issue.rows.tolist() == [200, 401] and issue.priority == "fix" and issue.label == "Rows that are not data"
    assert "Total amount funded" in issue.examples
    others = {i.check for i in issues} - {"Summary rows"}
    assert not others & {"Missing values", "Copies hidden by an identifier", "Duplicate rows", "Duplicate identifiers"}
    assert not [i for i in issues if i.columns == ["id"] and i.priority == "fix" and i.check == "Invalid data type"]


def test_positions_of_other_findings_still_fit_the_full_table():
    df = loans()
    df.loc[[250, 300, 350], "rate"] = -999
    df.loc[260, "amount"] = np.nan
    d = qde.explore(df, quiet=True)
    table = d.issues()
    code = table.index[table["problem"].str.contains("code for missing")][0]
    assert d.rows(code).index.tolist() == [250, 300, 350]
    gaps = table.index[table["problem"] == "Missing values"][0]
    assert d.rows(gaps).index.tolist() == [260] and table.loc[gaps, "observations"] == 1


def test_the_overview_leaves_them_out_and_says_so():
    d = qde.explore(loans(), quiet=True)
    assert d.overview()["missing"].sum() == 0
    text = d.report()
    assert "2 rows are not data" in text
    assert len(d) == 402  # nothing is removed without the user


def test_text_ids_and_repeated_footers():
    df = pd.DataFrame({"code": [f"C-{i}" for i in range(50)], "a": range(50), "b": range(50), "c": range(50)})
    df = pd.concat([df, pd.DataFrame({"code": ["Source: annual report", "Source: annual report"]})], ignore_index=True)
    issue, = [i for i in run_checks(df) if i.check == "Summary rows"]
    assert issue.count == 2
    assert not [i for i in run_checks(df) if i.check == "Duplicate rows"]


def test_real_rows_with_many_gaps_are_data():
    df = loans(footers=())
    df.loc[[10, 20], ["amount", "rate", "grade"]] = np.nan  # an ordinary id without values: a real loan
    assert [i for i in run_checks(df) if i.check == "Summary rows"] == []
    assert [i.count for i in run_checks(df) if i.check == "Missing values"] == [6]
    names = pd.DataFrame({"name": ["Ann Lee", "Bob Ray", "Cy Fox", "Di Roe", "Ed Poe"] * 8, "a": range(40), "b": range(40), "c": range(40)})
    names.loc[3, ["a", "b", "c"]] = np.nan
    assert [i for i in run_checks(names) if i.check == "Summary rows"] == []
