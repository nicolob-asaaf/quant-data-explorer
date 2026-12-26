"""Time structure: range, frequency, ordering, gaps and per-identifier coverage.

Weekends, overnight breaks and probable market holidays are labelled as such and
kept apart from unexplained gaps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from .parsing import as_datetime

DAY = pd.Timedelta(days=1)


@lru_cache(maxsize=None)
def holidays(year: int) -> dict[pd.Timestamp, str]:
    """Common exchange holidays. A hint for labelling gaps, not an exchange calendar."""
    from dateutil.easter import easter

    def nth(month: int, weekday: int, n: int) -> pd.Timestamp:
        first = pd.Timestamp(year, month, 1)
        return first + pd.Timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))

    def observed(month: int, day: int) -> pd.Timestamp:
        d = pd.Timestamp(year, month, day)
        return d - DAY if d.weekday() == 5 else d + DAY if d.weekday() == 6 else d

    sunday = pd.Timestamp(easter(year))
    last_may = pd.Timestamp(year, 5, 31)
    out = {
        pd.Timestamp(year, 1, 1): "New Year's Day", observed(1, 1): "New Year's Day",
        nth(1, 0, 3): "Martin Luther King Jr. Day (US)", nth(2, 0, 3): "Presidents' Day (US)",
        sunday - 2 * DAY: "Good Friday", sunday + DAY: "Easter Monday (Europe)",
        pd.Timestamp(year, 5, 1): "Labour Day (Europe)",
        last_may - pd.Timedelta(days=last_may.weekday()): "Memorial Day (US)",
        observed(7, 4): "Independence Day (US)", nth(9, 0, 1): "Labor Day (US)",
        nth(11, 3, 4): "Thanksgiving (US)", pd.Timestamp(year, 12, 25): "Christmas",
        observed(12, 25): "Christmas", pd.Timestamp(year, 12, 26): "Boxing Day (Europe)",
    }
    if year >= 2022:
        out[observed(6, 19)] = "Juneteenth (US)"
    return out


def holiday_hint(date: pd.Timestamp) -> str:
    date = pd.Timestamp(date).normalize()
    return holidays(date.year).get(date, "")


@dataclass
class TimeReport:
    column: str
    n: int
    missing: int
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    unique: int = 0
    repeated: int = 0  # rows whose timestamp also appears earlier in the column
    frequency: str = "unknown"
    step: pd.Timedelta | None = None
    irregular_pct: float = 0.0
    sorted_overall: bool = True
    sorted_within: bool | None = None  # within each identifier, if there is one
    out_of_order: int = 0
    weekend_rows: int = 0
    deltas: pd.DataFrame = field(default_factory=pd.DataFrame)
    gaps: pd.DataFrame = field(default_factory=pd.DataFrame)
    duplicate_keys: int = 0  # rows repeating an (identifier, timestamp) pair
    entity: str | None = None

    @property
    def unexplained(self) -> pd.DataFrame:
        return self.gaps[self.gaps["status"] == "unexplained"] if len(self.gaps) else self.gaps


def humanize(delta: pd.Timedelta) -> str:
    """'5 min', '2 days', ... with one unit where possible."""
    seconds = delta.total_seconds()
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "min"), (1, "sec")):
        if seconds >= size:
            value = seconds / size
            plural = "s" if unit in ("day", "hour") and value != 1 else ""
            return f"{value:.4g} {unit}{plural}"
    return f"{seconds * 1e3:.4g} ms" if seconds >= 1e-3 else f"{seconds * 1e6:.4g} µs"


def infer_frequency(stamps: pd.DatetimeIndex) -> tuple[str, pd.Timedelta | None]:
    """Name the usual spacing of sorted, unique timestamps."""
    if len(stamps) < 3:
        return "unknown", None
    diffs = pd.Series(stamps[1:] - stamps[:-1])
    mode, median = diffs.mode().iloc[0], diffs.median()
    if (diffs == mode).mean() < 0.5 and median > pd.Timedelta(days=20):
        mode = median  # months and quarters have no single exact length
    days = mode / DAY
    if days == 1 or (median == DAY and days < 1):
        weekend = (stamps.day_of_week >= 5).mean()
        return ("business daily" if weekend < 0.02 else "calendar daily"), DAY
    if days < 1:
        share = (diffs == mode).mean()
        if share < 0.7:  # events, not a clock: a missing tick is not a gap
            often = f", often {humanize(mode)}" if share >= 0.3 else ""
            return f"irregular intraday (median {humanize(median)}{often})", median
        return f"every {humanize(mode)}", mode
    for label, lo, hi in (("weekly", 6, 8), ("monthly", 27, 32), ("quarterly", 88, 93), ("yearly", 360, 370)):
        if lo <= days <= hi:
            return label, mode
    if (diffs == mode).mean() < 0.5:
        return f"irregular (median {humanize(median)})", median
    return f"about every {humanize(mode)}", mode


def _find_gaps(stamps: pd.DatetimeIndex, frequency: str, step: pd.Timedelta | None) -> pd.DataFrame:
    """Rows: start, end, missing observations, status (expected | unexplained) and reason."""
    columns = ["after", "before", "missing", "status", "reason"]
    if step is None or len(stamps) < 3 or frequency.startswith("irregular"):
        return pd.DataFrame(columns=columns)
    rows: list[tuple] = []
    if frequency in ("business daily", "calendar daily"):
        days = stamps.normalize().unique()
        full = pd.date_range(days[0], days[-1], freq="D" if frequency == "calendar daily" else "B")
        absent = full.difference(days)
        if len(absent):
            block = np.cumsum(np.r_[True, np.diff(full.get_indexer(absent)) != 1])
            for _, run in pd.Series(absent).groupby(block):
                hints = [holiday_hint(d) for d in run] if frequency == "business daily" else [""]
                explained = all(hints)
                reason = ", ".join(dict.fromkeys(h for h in hints if h))
                rows.append((days[days < run.iloc[0]][-1], days[days > run.iloc[-1]][0], len(run),
                             "expected" if explained else "unexplained",
                             f"probable holiday: {reason}" if explained else (f"partly {reason}" if reason else "")))
    else:
        diffs = stamps[1:] - stamps[:-1]
        where = np.flatnonzero(diffs > step * 1.5)
        if step < DAY and len(where):
            a, b = stamps[where], stamps[where + 1]
            crosses = a.normalize() != b.normalize()
            # An overnight break counts as expected when most day changes have one.
            day_changes = int((stamps[1:].normalize() != stamps[:-1].normalize()).sum())
            regular_break = day_changes > 0 and crosses.sum() / day_changes > 0.5
            # So does a pause that starts at the same time on most days, such as a closed session.
            days, starts = stamps.normalize().nunique(), pd.Series(a - a.normalize())
            common = starts.map(starts.value_counts()).to_numpy()
            daily = (common >= max(5, 0.5 * days)) & ((b - a) < DAY)
            for x, y, over, recurring in zip(a, b, crosses, daily):
                missing = int(round((y - x) / step)) - 1
                if recurring and not (over and regular_break):
                    rows.append((x, y, missing, "expected", "pause at the same time on most days"))
                    continue
                if over and regular_break:
                    inside = pd.date_range(x.normalize() + DAY, y.normalize() - DAY, freq="B")
                    unexplained = [d for d in inside if not holiday_hint(d)]
                    if unexplained:
                        rows.append((x, y, missing, "unexplained", f"{len(unexplained)} full weekday(s) absent"))
                    else:
                        rows.append((x, y, missing, "expected", "session break, weekend or holiday"))
                else:
                    rows.append((x, y, missing, "unexplained", "inside a session" if regular_break else ""))
        else:
            for i in where:
                rows.append((stamps[i], stamps[i + 1], int(round(diffs[i] / step)) - 1, "unexplained", ""))
    return pd.DataFrame(rows, columns=columns)


def analyze(df: pd.DataFrame, time_col: str, entity_col: str | None = None) -> TimeReport:
    """Describe the time axis of a dataset.

    Gaps are measured on the pooled timestamps, so a date counts as a gap here only
    when *no* identifier has it.  Use :func:`coverage` for gaps by identifier.
    """
    ts = as_datetime(df[time_col])
    report = TimeReport(time_col, len(ts), int(ts.isna().sum()), entity=entity_col)
    valid = ts.dropna()
    if valid.empty:
        return report
    stamps = pd.DatetimeIndex(np.sort(valid.unique()))
    report.start, report.end, report.unique = stamps[0], stamps[-1], len(stamps)
    report.repeated = len(valid) - len(stamps)
    report.sorted_overall = bool(valid.is_monotonic_increasing)
    report.weekend_rows = int((valid.dt.day_of_week >= 5).sum())

    previous = valid.shift()
    if entity_col:
        ids = df[entity_col].reindex(valid.index) if valid.index.is_unique else df[entity_col][ts.notna()]
        previous = valid.groupby(ids.to_numpy(), dropna=False).shift()
        report.duplicate_keys = int(pd.DataFrame({"e": ids.to_numpy(), "t": valid.to_numpy()}).duplicated().sum())
    backwards = int((valid < previous).sum())
    report.out_of_order = backwards
    if entity_col:
        report.sorted_within = backwards == 0

    report.frequency, report.step = infer_frequency(stamps)
    if len(stamps) > 1:
        diffs = pd.Series(stamps[1:] - stamps[:-1])
        counts = diffs.value_counts()
        report.deltas = pd.DataFrame({
            "time difference": [humanize(d) for d in counts.index[:10]],
            "count": counts.to_numpy()[:10],
            "share %": (100 * counts.to_numpy()[:10] / len(diffs)).round(2),
        })
    report.gaps = _find_gaps(stamps, report.frequency, report.step)
    if len(stamps) > 2 and report.step is not None:
        if report.frequency == "business daily":
            expected = len(pd.bdate_range(stamps[0], stamps[-1]))
            report.irregular_pct = 100 * max(expected - len(stamps), 0) / expected
        else:
            diffs = pd.Series(stamps[1:] - stamps[:-1])
            tolerance = 0.15 if report.step > pd.Timedelta(days=20) else 0.001
            report.irregular_pct = 100 * float(((diffs / report.step - 1).abs() > tolerance).mean())
    return report


def coverage(df: pd.DataFrame, time_col: str, entity_col: str) -> pd.DataFrame:
    """Observations and date coverage by identifier.

    'expected' counts the timestamps that appear anywhere in the dataset between the
    identifier's own first and last observation. Dates on which nothing trades are
    therefore never counted as missing.
    """
    frame = pd.DataFrame({"e": df[entity_col].to_numpy(), "t": as_datetime(df[time_col]).to_numpy()}).dropna()
    columns = [entity_col, "rows", "first", "last", "timestamps", "duplicate timestamps",
               "expected", "missing", "coverage %", "starts late", "ends early"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    codes, calendar = pd.factorize(frame["t"], sort=True)
    frame["code"] = codes
    grouped = frame.groupby("e", observed=True)
    out = grouped.agg(rows=("t", "size"), first=("t", "min"), last=("t", "max"),
                      timestamps=("code", "nunique"), lo=("code", "min"), hi=("code", "max")).reset_index()
    out["duplicate timestamps"] = out["rows"] - out["timestamps"]
    out["expected"] = out["hi"] - out["lo"] + 1
    out["missing"] = out["expected"] - out["timestamps"]
    out["coverage %"] = (100 * out["timestamps"] / out["expected"]).round(2)
    out["starts late"] = out["lo"] > 0
    out["ends early"] = out["hi"] < len(calendar) - 1
    out = out.rename(columns={"e": entity_col}).sort_values(["coverage %", "rows"], kind="stable")
    return out[columns].reset_index(drop=True)


def missing_for_entity(df: pd.DataFrame, time_col: str, entity_col: str, entity: object) -> pd.DataFrame:
    """Timestamps other identifiers have, but this one lacks inside its own life span."""
    ts = as_datetime(df[time_col])
    calendar = pd.DatetimeIndex(np.sort(ts.dropna().unique()))
    own = pd.DatetimeIndex(ts[df[entity_col] == entity].dropna().unique())
    if own.empty:
        return pd.DataFrame({"missing timestamp": [], "weekday": []})
    window = calendar[(calendar >= own.min()) & (calendar <= own.max())]
    absent = window.difference(own)
    return pd.DataFrame({"missing timestamp": absent, "weekday": absent.day_name()})


def counts_over_time(ts: pd.Series, max_bins: int = 300) -> pd.DataFrame:
    """Observation counts per period, with a period that keeps the chart readable."""
    valid = as_datetime(ts).dropna()
    if valid.empty:
        return pd.DataFrame({"period": [], "rows": []})
    span = valid.max() - valid.min()
    for freq, size in (("min", "1min"), ("h", "1h"), ("D", "1D"), ("W", "7D"), ("MS", "30D"), ("YS", "365D")):
        if span / pd.Timedelta(size) <= max_bins:
            break
    counts = pd.Series(1, index=pd.DatetimeIndex(valid)).resample(freq).sum()
    return pd.DataFrame({"period": counts.index, "rows": counts.to_numpy()})
