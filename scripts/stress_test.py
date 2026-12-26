"""Small datasets with known errors: what is found, what is missed, what is a false alarm.

    python scripts/stress_test.py            table for this version
    python scripts/stress_test.py --json     the same as JSON, to compare versions

An error counts as found only when the right kind of finding names the right column and,
where rows are known, covers every planted row. Any other "likely error" or "needs
review" is a false alarm. Nothing is tuned to make this table look good: the misses stay.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)) if "--installed" not in sys.argv else None


@dataclass
class Plant:
    name: str
    checks: tuple[str, ...]  # findings that count; "leaks" means d.leaks(target)
    column: str = ""
    rows: list[int] = field(default_factory=list)
    text: str = ""  # must appear in the finding


@dataclass
class Case:
    name: str
    df: pd.DataFrame
    plants: list[Plant]
    target: str = ""
    raw: str = ""  # file content, when the file itself is the problem
    related: tuple[str, ...] = ()  # findings that follow from a planted error


def cases(seed: int = 2024, big_table: bool = True) -> list[Case]:
    rng = np.random.default_rng(seed)
    pick = lambda n, k: sorted(rng.choice(np.arange(5, n - 5), k, replace=False).tolist())  # noqa: E731
    out = []

    # 1. daily prices
    days = pd.bdate_range("2022-01-03", periods=500)
    px = pd.concat([pd.DataFrame({"date": days, "ticker": t, "close": (p * np.exp(np.cumsum(rng.normal(0, 0.015, 500)))).round(2),
                                  "volume": rng.lognormal(12, 0.4, 500).round()}) for t, p in zip(["AA", "BB", "CC", "DD"], [15, 60, 140, 900])], ignore_index=True)
    hundred, code, negative = pick(1990, 8), pick(1990, 6), pick(1990, 2)
    px.loc[hundred, "close"] *= 100
    pair = [1200, 1201]  # two wrong rows in a row
    px.loc[pair, "close"] *= 100
    px.loc[code, "volume"] = -999
    px.loc[[r for r in negative if r not in code], "volume"] = -1500
    out.append(Case("Daily prices", px, [
        Plant("8 prices ×100", ("Unit errors",), "close", hundred), Plant("2 adjacent prices ×100", ("Unit errors",), "close", pair),
        Plant("-999 as missing", ("Placeholder for missing",), "volume", code),
        Plant("negative volume", ("Impossible values",), "volume", [r for r in negative if r not in code])]))

    # 2. order book
    n = 3_000
    mid = 100 + np.cumsum(rng.choice([-0.01, 0, 0.01], n))
    book = pd.DataFrame({"ts_ns": 1_700_000_000_000_000_000 + np.cumsum(rng.integers(1, 9, n)) * 50_000_000, "bid_px_0": (mid - 0.01).round(2),
                         "ask_px_0": (mid + 0.01).round(2), "bid_sz_0": rng.integers(1, 900, n), "ask_sz_0": rng.integers(1, 900, n)})
    crossed, zero = pick(n, 5), pick(n, 3)
    book.loc[crossed, "bid_px_0"] = book.loc[crossed, "ask_px_0"] + 0.05
    book.loc[zero, "ask_px_0"] = 0.0
    swap = pick(n, 1)[0]
    book.iloc[[swap, swap + 1]] = book.iloc[[swap + 1, swap]].to_numpy()
    book = book.astype({"ts_ns": "int64", "bid_sz_0": "int64", "ask_sz_0": "int64"})
    out.append(Case("Order book", book, [
        Plant("bid above ask", ("Impossible values",), "bid_px_0", crossed), Plant("zero ask", ("Impossible values",), "ask_px_0", zero),
        Plant("2 rows out of order", ("Chronological order",), "ts_ns"), Plant("epoch timestamps", ("Invalid data type",), "ts_ns")]))

    # 3. credit with a yes/no target
    n = 1_500
    bad = rng.random(n) < 0.15
    credit = pd.DataFrame({"loan_id": range(5_000, 5_000 + n), "age": rng.integers(19, 75, n), "income": rng.normal(2800, 700, n).round(),
                           "purpose": rng.choice(["car", "home", "study"], n), "fees_after_default": np.where(bad, rng.normal(300, 40, n), 0).round(),
                           "collection_date_known": np.where(bad, 1.0, np.nan), "default": np.where(bad, "yes", "no")})
    nines, old = pick(n, 20), pick(n, 2)
    credit.loc[nines, "income"] = 99_999_999
    credit.loc[old, "age"] = 190
    credit.loc[pick(n, 25), "purpose"] = "Car"
    copies = credit.sample(12, random_state=1)
    credit = pd.concat([credit, copies.assign(loan_id=range(9_000, 9_012))], ignore_index=True)
    out.append(Case("Credit, yes/no target", credit, [
        Plant("99999999 as missing", ("Placeholder for missing",), "income", nines), Plant("age 190", ("Impossible values",), "age", old),
        Plant("Car / car", ("Inconsistent formatting",), "purpose"), Plant("12 copies with a new id", ("Copies hidden by an identifier",), "loan_id", list(range(n, n + 12))),
        Plant("fee charged after default", ("leaks",), "fees_after_default"), Plant("filled only after default", ("leaks",), "collection_date_known")],
        target="default", related=("Missing values",)))

    # 4. energy: hidden dates, two countries per day, target partly known
    d = 700
    shared = pd.DataFrame(rng.normal(size=(d, 10)), columns=[f"FR_{c}" for c in "ABCDEFGHIJ"])
    shared.insert(0, "DAY_ID", rng.permutation(1_200)[:d])
    shared["period"] = [int(x.strftime("%Y%m%d")) for x in pd.date_range("2020-01-01", periods=d)]
    shared["x7"] = (pd.date_range("2020-01-01", periods=d) - pd.Timestamp("1970-01-01")).days  # days since 1970, no hint in the name
    both = pd.concat([shared.iloc[90:].assign(COUNTRY="DE"), shared.assign(COUNTRY="FR")], ignore_index=True)
    both["PRICE"] = rng.normal(50, 9, len(both)).round(2)
    out.append(Case("Energy, hidden dates", both, [
        Plant("rows share a day", ("Rows that belong together",), text="GroupKFold"), Plant("date as YYYYMMDD", ("Invalid data type",), "period"),
        Plant("day number without a hint", ("Invalid data type",), "x7")], related=("Potentially duplicated columns", "Missing dates by identifier")))

    # 5. monthly macro data with publication dates
    months = pd.date_range("1990-01-01", periods=300, freq="MS")
    macro = pd.DataFrame({"month": months, "published_at": months + pd.Timedelta(days=43), "cpi": (100 + np.cumsum(rng.normal(0.2, 0.08, 300))).round(2)})
    tenth = 150
    macro.loc[tenth, "cpi"] /= 10
    macro = macro.drop(index=[80, 81]).reset_index(drop=True)
    out.append(Case("Monthly macro", macro, [
        Plant("published 43 days later", ("Publication delay",), "month"), Plant("one value ÷10", ("Unit errors",), "cpi", [tenth - 2]),
        Plant("2 months missing", ("Missing time intervals",), "month")]))

    # 6. time zones: local time with a clock change, and mixed offsets
    local = pd.date_range("2024-03-29", periods=24 * 6, freq="h", tz="Europe/Berlin")
    zones = pd.DataFrame({"time": [t.strftime("%Y-%m-%d %H:%M") for t in local], "load": rng.normal(50, 4, len(local)).round(2)})
    zones["event_utc"] = [t.isoformat() if i % 2 else t.tz_convert("UTC").isoformat() for i, t in enumerate(local)]
    out.append(Case("Time zones", zones, [
        Plant("hour lost at the clock change", ("Missing time intervals",), "time"), Plant("mixed UTC offsets in one column", ("Inconsistent date formats", "Mixed time zones"), "event_utc")]))

    # 7. mixed date formats
    base = pd.date_range("2023-01-01", periods=400)
    text = base.strftime("%Y-%m-%d").astype(object).to_numpy().copy()
    other, wrong = pick(400, 40), [77, 210]
    text[other] = base[other].strftime("%d/%m/%Y")
    text[wrong] = "2023-02-31"
    dates = pd.DataFrame({"date": text, "us_or_eu": [f"{a:02}/{b:02}/2023" for a, b in rng.integers(1, 13, (400, 2))], "x": rng.normal(size=400).round(3)})
    out.append(Case("Mixed date formats", dates, [
        Plant("two formats", ("Inconsistent date formats",), "date"), Plant("31 February", ("Invalid data type",), "date", wrong),
        Plant("day or month first", ("Ambiguous dates",), "us_or_eu")], related=("Missing time intervals",)))

    # 8. everything stored as text
    words = pd.DataFrame({"Amount": [f"${v:,.2f}" for v in rng.lognormal(7, 0.6, 300)], "Share": [f"{v:.1f}%" for v in rng.uniform(0, 9, 300)],
                          "Region": rng.choice(["North", "South"], 300), "Active": rng.choice(["Yes", "No"], 300)})
    odd = pick(300, 3)
    words.loc[odd, "Amount"] = "see note"
    words.loc[pick(300, 20), "Region"] = "North "
    words.loc[[11], "Region"] = "Nroth"
    out.append(Case("All text", words, [
        Plant("text in a number column", ("Invalid data type",), "Amount", odd), Plant("trailing spaces", ("Inconsistent formatting",), "Region"),
        Plant("typo Nroth", ("Unexpected categories",), "Region", [11]), Plant("percent as text", ("Invalid data type",), "Share")]))

    # 9. an empty column, a constant one and a copy
    hollow = pd.DataFrame({"id": range(200), "note": np.nan, "currency": "EUR", "v": rng.normal(size=200).round(3)})
    hollow["v2"] = hollow["v"]
    hollow["v_cents"] = hollow["v"] * 100
    out.append(Case("Empty column", hollow, [
        Plant("empty column", ("Empty columns",), "note"), Plant("constant column", ("Constant columns",), "currency"),
        Plant("identical column", ("Duplicated columns",), "v2"), Plant("same in another unit", ("Potentially duplicated columns",), "v_cents")]))

    # 10. a single row
    out.append(Case("A single row", pd.DataFrame({"date": ["2024-01-02"], "price": [-5.0], "high": [1.0], "low": [2.0]}), [
        Plant("high below low", ("Impossible values",), "high", [0]), Plant("negative price", ("Impossible values",), "price", [0])]))

    # 11. repeated column names, a title and a total
    body = "\n".join(f"2024-01-{i:02},{i * 1.5},{i * 2.5}" for i in range(1, 29))
    out.append(Case("Repeated names", pd.DataFrame(), [Plant("repeated names", ("note",), text="repeated column names"), Plant("title above", ("note",), text="Skipped"),
                                                       Plant("total row", ("Summary rows",), "day", [28])],
                    raw=f"Desk report\nInternal\n\nday,value,value\n{body}\nTotal,609,1015\n", related=("Invalid data type", "Outliers")))

    # 12. customers: near copies and rows that differ slightly
    m = 900
    people = pd.DataFrame({"customer_id": rng.integers(0, 5_000, m), "when": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 10_000_000, m), unit="s"),
                           "amount": rng.lognormal(3, 0.7, m).round(2)})
    near = people.iloc[:15].copy()
    near["amount"] += 0.01
    people = pd.concat([people, near], ignore_index=True)
    people["row_id"] = range(len(people))
    out.append(Case("Near copies", people, [Plant("15 copies that differ by 0.01", ("Copies hidden by an identifier", "Near copies"))], related=("Duplicate identifiers",)))

    # 13. a feature from tomorrow, and a stale price
    k = 1_000
    ret = rng.normal(0, 0.01, k)
    signals = pd.DataFrame({"date": pd.bdate_range("2019-01-01", periods=k), "price": 100 * np.exp(np.cumsum(ret)), "signal_a": rng.normal(size=k),
                            "signal_b": np.r_[ret[1:], np.nan] + rng.normal(0, 0.001, k), "fwd_ret": np.r_[ret[1:], np.nan]})
    signals.loc[400:430, "price"] = signals.loc[400, "price"]
    out.append(Case("Signals and leaks", signals, [Plant("copy of the target", ("leaks",), "signal_b"), Plant("price stuck for 31 days", ("Stale values",), "price")],
                    target="fwd_ret", related=("Missing values",)))

    # 14. clean tables: anything serious is a false alarm
    out.append(Case("Clean prices", pd.concat([pd.DataFrame({"date": days, "ticker": t, "close": 50 * np.exp(np.cumsum(rng.normal(0, 0.012, 500))),
                                                             "volume": rng.lognormal(12, 0.4, 500).round()}) for t in "WXYZ"], ignore_index=True), []))
    out.append(Case("Clean features", pd.DataFrame(rng.normal(size=(2_000, 15))).add_prefix("x").assign(y=rng.integers(0, 2, 2_000)), [], target="y"))
    out.append(Case("Clean hourly energy", pd.DataFrame({"time": pd.date_range("2023-01-01", periods=4_000, freq="h"),
                                                         "price": 60 + 20 * np.sin(np.arange(4_000) * 2 * np.pi / 24) + rng.normal(0, 5, 4_000)}), []))

    # 15. one million rows
    if not big_table:
        return out
    n = 1_000_000
    big = pd.DataFrame({"trade_id": np.arange(n), "timestamp": pd.date_range("2024-01-02", periods=n, freq="s"), "symbol": rng.choice([f"S{i:02}" for i in range(50)], n),
                        "size": rng.integers(1, 500, n), "side": rng.choice(["B", "S"], n)})
    big["price"] = (20 + 3 * pd.factorize(big["symbol"], sort=True)[0]) * np.exp(rng.normal(0, 0.001, n))
    slips, lost = pick(n, 7), pick(n, 300)
    big.loc[slips, "price"] *= 100
    big.loc[lost, "size"] = -999
    out.append(Case("1 million rows", big, [Plant("7 prices ×100", ("Unit errors",), "price", slips), Plant("-999 as missing", ("Placeholder for missing",), "size", lost)]))
    return out


def score(case: Case, folder: Path) -> dict:
    import qde
    from qde import quality

    path = folder / "data.csv"
    path.write_text(case.raw, encoding="utf-8") if case.raw else case.df.to_csv(path, index=False)
    begin = time.perf_counter()
    result = {"dataset": case.name, "planted": [p.name for p in case.plants], "found": [], "missed": [], "false alarms": []}
    try:
        d = qde.load(path, quiet=True)
        notes = " ".join(d._ds.notes)
        d.overview()
        issues = quality.run_checks(d._ds.current)
        leaks = d.leaks(case.target) if case.target and hasattr(d, "leaks") else pd.DataFrame({"feature": []})
    except Exception as exc:  # a crash is a result too
        result["missed"] = result["planted"]
        result["false alarms"] = [f"CRASH {type(exc).__name__}: {exc}"]
        result["seconds"] = round(time.perf_counter() - begin, 1)
        return result
    result["seconds"] = round(time.perf_counter() - begin, 1)

    explained: set[int] = set()
    used_features: set[str] = set()
    for p in case.plants:
        if p.checks == ("leaks",):
            good = p.column in set(leaks["feature"])
            used_features.add(p.column)
        elif p.checks == ("note",):
            good = p.text in notes
        else:
            hits = [k for k, i in enumerate(issues) if i.check in p.checks and (not p.column or p.column in i.columns) and p.text in i.message + i.treatment]
            covered = {r for k in hits for r in issues[k].rows.tolist()}
            good = bool(hits) and set(p.rows[:2_000]) <= covered
            explained |= set(hits)
        result["found" if good else "missed"].append(p.name)
    planted_columns = {p.column for p in case.plants if p.column}
    for k, i in enumerate(issues):
        if k in explained or i.severity == quality.INFO or i.check in case.related:
            continue
        if i.check in ("Outliers", "Invalid data type") and set(i.columns) & planted_columns:
            continue  # the same planted error seen by another check
        result["false alarms"].append(f"{i.check}: {', '.join(map(str, i.columns[:2]))} ({i.count})")
    result["false alarms"] += [f"leaks: {f}" for f in leaks["feature"] if f not in used_features]
    return result


def main() -> None:
    warnings.simplefilter("ignore")
    with tempfile.TemporaryDirectory() as folder:
        results = [score(c, Path(folder)) for c in cases()]
    if "--json" in sys.argv:
        print(json.dumps(results))
        return
    print("| Dataset | Planted | Found | Missed | False alarms | Seconds |\n|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['dataset']} | {len(r['planted'])} | {len(r['found'])} | {'; '.join(r['missed']) or '–'} | {'; '.join(r['false alarms']) or '–'} | {r['seconds']} |")
    print(f"\nFound {sum(len(r['found']) for r in results)} of {sum(len(r['planted']) for r in results)} planted errors, "
          f"with {sum(len(r['false alarms']) for r in results)} false alarms.")


if __name__ == "__main__":
    main()
