"""A one-page summary in plain English, including what was not checked."""

from __future__ import annotations

import textwrap

import pandas as pd

from .cleaning import Dataset
from .profiling import WIDE, Overview
from .quality import ERROR, INFO, REVIEW, Issue

WIDTH = 100
MAX_LISTED = 7


def _bullets(items: list[str], more: int = 0) -> list[str]:
    lines = []
    for item in items:
        lines += textwrap.wrap(" ".join(item.replace("`", "").split()), WIDTH, initial_indent="- ", subsequent_indent="  ", max_lines=2, placeholder=" …")
    if more > 0:
        lines.append(f"- and {more} more: d.issues()")
    return lines or ["- Nothing."]


def _finding(number: int, issue: Issue) -> str:
    where = ", ".join(map(str, issue.columns[:3])) + (f" +{len(issue.columns) - 3}" if len(issue.columns) > 3 else "")
    return f"[{number}] {issue.check}" + (f" in {where}" if where else "") + f": {issue.count:,}. {issue.examples or issue.message}"


def _decide(number: int, issue: Issue) -> str:
    where = ", ".join(map(str, issue.columns[:3]))
    return f"[{number}] {where + ': ' if where else ''}{issue.treatment}"


def not_checked(df: pd.DataFrame, overview: Overview, issues: list[Issue]) -> list[str]:
    """What this data gave no chance to check, then what no automatic check can know."""
    out = []
    failed = [i for i in issues if i.check == "Check failed"]
    out += [f"This check failed and gave no result: {i.message}" for i in failed]
    if not overview.time_columns:
        out.append("No date column was recognised: gaps, time order, unit errors and publication dates were not checked. "
                   "If there is one under another name, convert it first.")
    if not overview.entity_columns:
        out.append("No repeating identifier was recognised: outliers were judged over the whole column, not within each asset or customer.")
    if not overview.key and len(df) > 1:
        out.append("What identifies a row is unknown, so repeated records may be missed.")
    if df.shape[1] > WIDE:
        out.append(f"Only a sample of the {df.shape[1]:,} columns was checked in detail.")
    text = [c for c, k in overview.kinds.items() if k == "text" and c not in overview.time_columns]
    if text:
        out.append(f"The content of free text was not read ({', '.join(map(str, text[:3]))}{' …' if len(text) > 3 else ''}).")
    out += [
        "Whether features give the target away: run d.leaks(\"target\", time=\"date\").",
        "Whether the values agree with the source, and what each column means. Ask for the data dictionary.",
        "Copies that differ slightly, splits and dividends, missing (delisted) names, and the time zone of the timestamps.",
    ]
    return out


def build(ds: Dataset, overview: Overview, issues: list[Issue]) -> str:
    df = ds.current
    wrong = [(n, i) for n, i in enumerate(issues) if i.severity == ERROR]
    look = [(n, i) for n, i in enumerate(issues) if i.severity == REVIEW and i.check != "Check failed"]
    known = sum(i.severity == INFO for i in issues)
    changes = len(ds.log)
    lines = [f"REPORT: {' '.join(ds.name.split())[:60]}, {len(df):,} rows × {df.shape[1]:,} columns", ""]
    lines += ["WHAT ONE ROW IS", *_bullets(overview.sentences[1:4] if len(overview.sentences) > 1 else overview.sentences), ""]
    lines += [f"WHAT IS WRONG ({len(wrong)} surely wrong, {len(look)} to look at, {known} good to know)"]
    listed = wrong[:MAX_LISTED]
    lines += [f"Surely wrong{'' if changes == 0 else ', still in the data'}:", *_bullets([_finding(n, i) for n, i in listed], len(wrong) - len(listed))]
    lines += ["Look at this:", *_bullets([_finding(n, i) for n, i in look[:MAX_LISTED]], len(look) - MAX_LISTED), ""]
    lines += [f"WHAT WAS CHANGED ({changes} change{'' if changes == 1 else 's'}, the original is kept)"]
    shown = [f"{e.step}. {e.action}" for e in ds.log[:6]]
    if changes > 6:
        shown.append(f"and {changes - 6} more: d.log")
    lines += [*_bullets(shown), ""]
    open_points = [_decide(n, i) for n, i in wrong + look]
    lines += ["WHAT YOU STILL HAVE TO DECIDE", *_bullets(open_points[:5], 0)]
    if len(open_points) > 5:
        lines.append(f"- and {len(open_points) - 5} more: d.issues()")
    lines += ["", "WHAT WAS NOT CHECKED", *_bullets(not_checked(df, overview, issues))]
    return "\n".join(line[:110] for line in lines)
