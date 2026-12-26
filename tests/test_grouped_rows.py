"""Item 2: rows that belong together."""

import numpy as np
import pandas as pd

from qde.quality import REVIEW, run_checks

RNG = np.random.default_rng(2)


def grouped(df):
    return [i for i in run_checks(df) if i.check == "Rows that belong together"]


def energy(days=749, single=130):
    shared = pd.DataFrame(RNG.normal(size=(days, 12)), columns=[f"DE_X{i}" for i in range(12)])
    shared.insert(0, "DAY_ID", RNG.permutation(5_000)[:days])
    frames = [shared.assign(COUNTRY=c) for c in ("DE", "FR")]
    only_one = shared["DAY_ID"].iloc[:single]
    frames[0] = frames[0][~frames[0]["DAY_ID"].isin(only_one)]
    df = pd.concat(frames).sample(frac=1, random_state=0).reset_index(drop=True)
    df.insert(0, "ID", range(len(df)))
    df["TARGET"] = RNG.normal(size=len(df))
    return df


def test_two_countries_share_one_day():
    df = energy()
    issue, = grouped(df)
    assert issue.meta["key"] == ["DAY_ID"] and issue.severity == REVIEW
    assert set(issue.meta["shared"]) == {f"DE_X{i}" for i in range(12)}
    assert {"COUNTRY", "TARGET"} <= set(issue.meta["changing"])
    text = issue.message + issue.treatment
    assert "749" in text and "130" in text and "COUNTRY" in text
    assert "Keep each `DAY_ID` on one side of train/test, for example with GroupKFold" in issue.treatment


def test_customers_with_fixed_attributes():
    people = pd.DataFrame({"customer_id": range(300), "birth_year": RNG.integers(1940, 2005, 300), "city": RNG.choice(list("ABCDEF"), 300),
                           "income": RNG.normal(3000, 800, 300).round()})
    visits = people.loc[RNG.integers(0, 300, 2_000)].reset_index(drop=True).assign(spend=RNG.normal(50, 9, 2_000))
    issue, = grouped(visits)
    assert issue.meta["key"] == ["customer_id"] and issue.meta["changing"] == ["spend"]


def test_ordinary_tables_are_left_alone(dirty):
    assert grouped(dirty) == []  # a price panel: the date repeats, but nothing is shared
    n = 3_000
    plain = pd.DataFrame({"order_id": range(n), "customer_id": RNG.integers(0, 400, n), "price": RNG.normal(size=n),
                          "qty": RNG.integers(1, 9, n), "currency": "EUR"})
    assert grouped(plain) == []
