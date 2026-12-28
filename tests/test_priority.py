"""Change 2: fix, decide or just know."""

import numpy as np
import pandas as pd

import qde
from qde.quality import run_checks

ORDER = ["fix", "decide", "just know"]


def test_every_finding_has_a_priority_and_the_table_is_sorted(dirty):
    table = qde.explore(dirty, quiet=True).issues()
    assert table.columns[0] == "priority" and "verdict" in table
    ranks = [ORDER.index(p) for p in table["priority"]]
    assert ranks == sorted(ranks) and set(table["priority"]) == set(ORDER)
    assert table.set_index("columns").loc["high, low", "priority"] == "fix"


def test_rare_but_valid_categories_are_just_know():
    df = pd.DataFrame({"purpose": ["car"] * 600 + ["house"] * 398 + ["wedding", "boat"], "x": range(1_000)})
    issue, = [i for i in run_checks(df) if i.check == "Unexpected categories"]
    assert issue.priority == "just know" and issue.count == 2


def test_a_likely_typo_is_still_a_decision():
    df = pd.DataFrame({"sector": ["Technology"] * 600 + ["Energy"] * 399 + ["Techology"], "x": range(1_000)})
    issue, = [i for i in run_checks(df) if i.check == "Unexpected categories"]
    assert issue.priority == "decide" and "Techology" in issue.examples


def test_common_categories_raise_nothing():
    df = pd.DataFrame({"purpose": ["car", "house", "boat", "wedding"] * 250, "x": range(1_000)})
    assert [i for i in run_checks(df) if i.check == "Unexpected categories"] == []


def test_credit_words_are_not_prices():
    """'open', 'last' and 'high' mean prices only when nothing else in the name says otherwise."""
    df = pd.DataFrame({"open_acc": [0, 0, 5, 9, 12, 7] * 50, "last_pymnt_amnt": [0.0, 150.0, 320.5, 99.0, 410.0, 88.0] * 50})
    df.loc[2:, "open_acc"] = df["open_acc"].clip(lower=1)
    df.loc[2:, "last_pymnt_amnt"] = df["last_pymnt_amnt"].clip(lower=50)
    assert [i.columns for i in run_checks(df) if i.check == "Impossible values"] == []
    px = pd.DataFrame({"last_price": [0.0] + [100.0, 101.0, 99.5] * 50, "adj_close": [0.0] + [50.0, 51.0, 49.5] * 50})
    assert len([i for i in run_checks(px) if i.check == "Impossible values"]) == 2


def test_the_text_report_uses_the_same_words(dirty):
    text = qde.explore(dirty, quiet=True).report()
    assert "to fix" in text and "to decide" in text and "just to know" in text
    assert np.isfinite(len(text))
