"""A one-page summary in plain English, including what was not checked."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .cleaning import Dataset
from .profiling import WIDE, Overview
from .quality import DECIDE, FIX, KNOW, Issue

WIDTH = 100


@dataclass
class ReportData:
    """What a report was made from. The table is never changed in place, so this stays as it was."""

    name: str
    df: pd.DataFrame
    overview: Overview
    issues: list[Issue]
    changes: list[str]
    unchecked: list[str]
    target: str | None = None


class Report(str):
    """The report as text. ``to_pdf`` writes the longer version with the full table and plots."""

    _data: ReportData | None

    def __new__(cls, text: str, data: ReportData | None = None) -> Report:
        out = super().__new__(cls, text)
        out._data = data
        return out

    def to_pdf(self, path: str | Path = "report.pdf") -> Path:
        """Write the report as an A4 PDF that also reads well in black and white, and return its path."""
        from .pdf import write

        return write(self._data, path)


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
    return f"[{number}] {issue.label}" + (f" in {where}" if where else "") + f": {issue.count:,}. {issue.examples or issue.message}"


def _decide(number: int, issue: Issue) -> str:
    where = ", ".join(map(str, issue.columns[:3]))
    return f"[{number}] {where + ': ' if where else ''}{issue.treatment}"


def not_checked(df: pd.DataFrame, overview: Overview, issues: list[Issue], target: str | None = None) -> list[str]:
    """What this data gave no chance to check, then what no automatic check can know."""
    out = []
    failed = [i for i in issues if i.check == "Check failed"]
    out += [f"This check failed and gave no result: {i.message}" for i in failed]
    if not overview.time_columns:
        numbers = next((i.meta["period"] for i in issues if i.meta.get("number")), None)
        out.append((f"`{numbers}` numbers the dates but does not say which dates they are. " if numbers else "") + "No date column was recognised: gaps, time order, unit errors and publication dates were not checked. "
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
    if target is not None and target not in df.columns:
        out.append(f"The target '{target}' is no longer in the data, so columns were not compared with it.")
    out += [
        "Whether features give the target away: run d.leaks(\"target\", time=\"date\")." if target not in df.columns else
        f"Leaks that need two columns together or that come later in time: run d.leaks(\"{target}\", time=\"date\").",
        "Whether the values agree with the source, and what each column means. Ask for the data dictionary.",
        "Copies that differ slightly, splits and dividends, missing (delisted) names, and the time zone of the timestamps.",
    ]
    return out


def build(ds: Dataset, overview: Overview, issues: list[Issue], target: str | None = None) -> Report:
    df = ds.current
    wrong = [(n, i) for n, i in enumerate(issues) if i.priority == FIX]
    look = [(n, i) for n, i in enumerate(issues) if i.priority == DECIDE and i.check != "Check failed"]
    known = sum(i.priority == KNOW for i in issues)
    changes = len(ds.log)
    lines = [f"REPORT: {' '.join(ds.name.split())[:60]}, {len(df):,} rows × {df.shape[1]:,} columns", ""]
    lines += ["WHAT ONE ROW IS", *_bullets(overview.sentences[1:4] if len(overview.sentences) > 1 else overview.sentences), ""]
    lines += [f"WHAT IS WRONG ({len(wrong)} to fix, {len(look)} to decide, {known} just to know)"]
    listed = wrong[:MAX_LISTED]
    lines += [f"Fix{'' if changes == 0 else ', still in the data'}:", *_bullets([_finding(n, i) for n, i in listed], len(wrong) - len(listed))]
    lines += ["Decide:", *_bullets([_finding(n, i) for n, i in look[:MAX_LISTED]], len(look) - MAX_LISTED), ""]
    lines += [f"WHAT WAS CHANGED ({changes} change{'' if changes == 1 else 's'}, the original is kept)"]
    shown = [f"{e.step}. {e.action}" for e in ds.log[:6]]
    if changes > 6:
        shown.append(f"and {changes - 6} more: d.log")
    lines += [*_bullets(shown), ""]
    open_points = [_decide(n, i) for n, i in wrong + look]
    lines += ["WHAT YOU STILL HAVE TO DECIDE", *_bullets(open_points[:5], 0)]
    if len(open_points) > 5:
        lines.append(f"- and {len(open_points) - 5} more: d.issues()")
    if any(i.code for i in issues):
        lines.append("- Code to copy for every finding: d.fixes(), or the last pages of d.report().to_pdf().")
    lines += ["", "WHAT WAS NOT CHECKED", *_bullets(unchecked := not_checked(df, overview, issues, target))]
    data = ReportData(" ".join(ds.name.split()), df, overview, issues, [f"{e.step}. {e.action}" for e in ds.log], unchecked, target)
    return Report("\n".join(line[:110] for line in lines), data)
