"""Cleaning with a safety net: the original never changes and every step is logged.

* **Safe** steps have one sensible reading and lose no information.
* **Suggested** steps need a decision; each offers options and a cautious default.
* **Manual** steps are the functions in :mod:`qde.operations`.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np
import pandas as pd

from . import operations as ops
from . import plain
from .operations import OpResult
from .parsing import NULL_TOKENS, infer_text_type, is_text, parse_boolean, parse_datetime, parse_numeric
from .profiling import CATEGORICAL, column_kind
from .quality import Issue, _canonical, case_variants, duplicates_are_justified

SCRIPT_HEADER = '''"""Cleaning steps exported from Quantitative Data Explorer.

Needs the `qde` package: run `pip install .` in its folder, or run this script from there.
"""
import numpy as np
import pandas as pd

from qde.cleaning import normalize_text
from qde.loading import load_file
from qde.parsing import as_datetime, parse_boolean, parse_datetime, parse_numeric, time_key
from qde.quality import outlier_bounds

df = load_file("INPUT_FILE")[0].df
'''


def _one_line(text: str, limit: int) -> str:
    """Text for a comment. Line breaks in the data must never end the comment."""
    text = " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


@dataclass
class LogEntry:
    step: int
    time: str
    mode: str
    action: str
    columns: str
    rows_before: int
    rows_after: int
    cells_changed: int
    code: str
    plain: str = ""


@dataclass
class Change:
    """Difference between two versions of a dataset."""

    rows_before: int
    rows_after: int
    added: list[str]
    removed: list[str]
    retyped: dict[str, str]
    cells: dict[str, int]
    examples: pd.DataFrame

    @property
    def total_cells(self) -> int:
        return sum(self.cells.values())


def compare_versions(before: pd.DataFrame, after: pd.DataFrame, limit: int = 20) -> Change:
    """What an operation changed, with before/after examples of edited cells."""
    added = [c for c in after.columns if c not in before.columns]
    removed = [c for c in before.columns if c not in after.columns]
    shared = [c for c in after.columns if c in before.columns]
    retyped = {c: f"{before[c].dtype} → {after[c].dtype}" for c in shared if before[c].dtype != after[c].dtype}
    cells, examples = {}, []
    if before.index.is_unique and after.index.is_unique:
        same_index = before.index.equals(after.index)
        common = after.index if same_index else after.index.intersection(before.index, sort=False)
        for col in shared:
            old = before[col] if same_index else before[col].reindex(common)
            new = after[col] if same_index else after[col].reindex(common)
            if old is new or old.equals(new):
                continue
            numeric = all(pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x) for x in (old, new))
            if numeric and old.dtype != new.dtype:
                old, new = old.astype("Float64"), new.astype("Float64")
            if old.dtype == new.dtype:
                differs = (old != new).fillna(True).astype(bool) & ~(old.isna() & new.isna())
            else:  # after a conversion, count only values that read differently
                differs = (old.astype("string") != new.astype("string")).fillna(True).astype(bool) & ~(old.isna() & new.isna())
            n = int(differs.sum())
            if n:
                cells[col] = n
                pick = differs[differs].index
                take = pd.DataFrame({"row": pick, "b": old[pick].astype("string").to_numpy(),
                                     "a": new[pick].astype("string").to_numpy()}).drop_duplicates(["b", "a"]).head(4)
                examples.append(pd.DataFrame({"row": take["row"], "column": col, "before": take["b"].fillna("(missing)"),
                                              "after": take["a"].fillna("(missing)")}))
    table = pd.concat(examples, ignore_index=True).head(limit) if examples else pd.DataFrame(
        columns=["row", "column", "before", "after"])
    return Change(len(before), len(after), added, removed, retyped, cells, table)


@dataclass
class Dataset:
    """A named dataset with its untouched original, current version, history and log."""

    name: str
    original: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    current: pd.DataFrame = field(init=False)
    log: list[LogEntry] = field(default_factory=list)
    version: str = field(default_factory=lambda: uuid.uuid4().hex)
    _undo: list[tuple[pd.DataFrame, str]] = field(default_factory=list)
    max_undo: int = 25
    plain_load: str = ""  # plain pandas code that reads the file, with YOUR_FILE as its path

    def __post_init__(self) -> None:
        self.current = self.original.copy(deep=False)

    def apply(self, result: OpResult, mode: str = "Manual") -> LogEntry:
        """Make an operation's result the current version and log it."""
        change = compare_versions(self.current, result.df)
        entry = LogEntry(len(self.log) + 1, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), mode, result.message,
                         ", ".join(map(str, result.columns[:8])), len(self.current), len(result.df),
                         change.total_cells, result.code, result.plain or result.code)
        self._undo.append((self.current, self.version))
        del self._undo[: -self.max_undo]
        self.current, self.version = result.df, uuid.uuid4().hex
        self.log.append(entry)
        return entry

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    def undo(self) -> LogEntry | None:
        if not self._undo:
            return None
        self.current, self.version = self._undo.pop()
        return self.log.pop()

    def reset(self) -> None:
        """Back to the original data, with an empty log."""
        self.current, self.version = self.original.copy(deep=False), uuid.uuid4().hex
        self.log.clear()
        self._undo.clear()

    def log_table(self) -> pd.DataFrame:
        return pd.DataFrame([vars(e) for e in self.log])

    def script(self, source: str = "INPUT_FILE") -> str:
        """Python script that repeats every logged step."""
        parts = [SCRIPT_HEADER.replace("INPUT_FILE", source)]
        parts += [f"# {e.step}. [{e.mode}] {_one_line(e.action, 400)}\n{e.code}\n" for e in self.log]
        return "\n".join(parts) + '\ndf.to_csv("cleaned.csv", index=False)\n'

    def plain_script(self, path: str = "YOUR_FILE") -> str:
        """The same steps with nothing but pandas and numpy, one comment per step."""
        load = self.plain_load or "df = pd.read_csv('YOUR_FILE', low_memory=False)"
        body = [f"# Read the data\n{load.replace(repr('YOUR_FILE'), repr(path))}\n"]
        body += [f"# {e.step}. {_one_line(e.action, 140)}\n{e.plain}\n" for e in self.log]
        body.append(f"# Check: the same size as in the exploration\nassert df.shape == {self.current.shape!r}\n"
                    "df.to_csv(\"cleaned.csv\", index=False)\n")
        text = "\n".join(body)
        imports = [f"import {m}" for m in ("gzip", "json") if f"{m}." in text]
        imports += (["import numpy as np"] if "np." in text else []) + ["import pandas as pd"]
        return "# Cleaning steps in plain pandas\n" + "\n".join(imports) + "\n\n" + text


# --------------------------------------------------------------------------- safe cleaning
@dataclass
class Step:
    """One safe step: apply with ``run(df)``."""

    key: str
    title: str
    column: str
    detail: str
    count: int
    run: Callable[[pd.DataFrame], OpResult]


def normalize_text(s: pd.Series, mapping: dict[str, str] | None = None) -> pd.Series:
    """Trim and collapse spaces, then apply an optional spelling map. Blank text becomes missing."""
    lookup: dict[object, object] = {}
    for value in s.dropna().unique():
        if isinstance(value, str):
            new: object = _canonical(value)
            new = (mapping or {}).get(new, new)
            if new != value or new == "":
                lookup[value] = new if new != "" else None
    if not lookup:
        return s
    blanks = [k for k, v in lookup.items() if v is None]
    swap = {k: v for k, v in lookup.items() if v is not None}
    out = s.replace(swap) if swap else s
    return out.mask(s.isin(blanks)) if blanks else out


def _strip_names(df: pd.DataFrame) -> OpResult:
    mapping = {c: _canonical(c) for c in df.columns if _canonical(c) != c}
    return ops.rename_columns(df, mapping)


def _drop_blank(df: pd.DataFrame) -> OpResult:
    out = df.dropna(how="all")
    return OpResult(out, f"Removed {len(df) - len(out):,} empty row(s).", "df = df.dropna(how='all')")


def _spaces(col: str) -> Callable[[pd.DataFrame], OpResult]:
    def run(df: pd.DataFrame) -> OpResult:
        out = ops._with(df, **{col: normalize_text(df[col])})
        return OpResult(out, f"Trimmed spaces in {col}.", f"df[{col!r}] = normalize_text(df[{col!r}])", [col],
                        plain.tidy_text(df[col]))
    return run


def _casing(col: str, mapping: dict[str, str]) -> Callable[[pd.DataFrame], OpResult]:
    def run(df: pd.DataFrame) -> OpResult:
        out = ops._with(df, **{col: normalize_text(df[col], mapping)})
        shown = ", ".join(f"{k!r} → {v!r}" for k, v in list(mapping.items())[:4])
        return OpResult(out, f"Unified capitals in {col}: {shown}.",
                        f"df[{col!r}] = normalize_text(df[{col!r}], {mapping!r})", [col],
                        plain.tidy_text(df[col], mapping))
    return run


def _nulls(col: str, tokens: list[str]) -> Callable[[pd.DataFrame], OpResult]:
    def run(df: pd.DataFrame) -> OpResult:
        result = ops.replace_values(df, col, {t: None for t in tokens})
        result.message = f"Marked {', '.join(map(repr, tokens[:4]))} in {col} as missing."
        return result
    return run


def _convert(col: str, to: str) -> Callable[[pd.DataFrame], OpResult]:
    return lambda df: ops.convert_type(df, col, to)


def plan_safe_steps(df: pd.DataFrame) -> list[Step]:
    """List the safe steps that apply. Later steps are planned on the result of earlier ones."""
    steps: list[Step] = []

    def add(key: str, title: str, column: str, detail: str, count: int, run: Callable[[pd.DataFrame], OpResult]) -> None:
        nonlocal df
        steps.append(Step(key, title, column, detail, count, run))
        df = run(df).df

    names = [c for c in df.columns if _canonical(c) != c]
    trimmed = [_canonical(c) for c in df.columns]
    if names and len(set(trimmed)) == len(trimmed) and all(trimmed):
        add("names", "Trim column names", "", ", ".join(map(repr, names[:4])), len(names), _strip_names)

    blank = df.isna().all(axis=1)
    if 0 < blank.sum() <= 0.05 * len(df):
        add("blank", "Remove empty rows", "", "no value in any column", int(blank.sum()), _drop_blank)

    for col in list(df.columns):
        if not is_text(df[col]):
            continue
        s = df[col]
        uniques = [u for u in s.dropna().unique() if isinstance(u, str)]
        spaced = [u for u in uniques if u != _canonical(u) or u == ""]
        if spaced:
            add(f"space:{col}", "Trim spaces", col, ", ".join(map(repr, spaced[:3])), int(s.isin(spaced).sum()), _spaces(col))
            s = df[col]
        tokens = [u for u in s.dropna().unique() if isinstance(u, str) and u.strip().lower() in NULL_TOKENS]
        if tokens:
            add(f"null:{col}", "Mark placeholders as missing", col, ", ".join(map(repr, tokens[:4])),
                int(s.isin(tokens).sum()), _nulls(col, tokens))
            s = df[col]

        inferred = infer_text_type(s)
        if inferred == "numeric":
            p = parse_numeric(s)
            if p.clean:
                extra = " (12% becomes 0.12)" if p.percent == "all" else " (decimal comma)" if p.decimal_comma else ""
                add(f"type:{col}", "Convert text to numbers", col, f"for example {s.dropna().iloc[0]!r}{extra}", p.n_ok,
                    _convert(col, "number"))
        elif inferred == "datetime":
            d = parse_datetime(s)
            if d.clean:
                add(f"type:{col}", "Convert text to dates", col, " and ".join(d.formats), d.n_ok, _convert(col, "datetime"))
        elif inferred == "boolean" and parse_boolean(s) is not None:
            add(f"type:{col}", "Convert text to true/false", col, ", ".join(map(repr, s.dropna().unique()[:4])),
                int(s.notna().sum()), _convert(col, "boolean"))
        elif column_kind(s) == CATEGORICAL:
            mapping = case_variants(s)
            if mapping:
                shown = ", ".join(f"{k!r} → {v!r}" for k, v in list(mapping.items())[:3])
                add(f"case:{col}", "Unify capitals", col, shown, int(s.isin(list(mapping)).sum()), _casing(col, mapping))

    ok, why = duplicates_are_justified(df)
    if ok:
        count = int(df.duplicated().sum())
        add("duplicates", "Remove exact duplicate rows", "", why, count, lambda d: ops.drop_duplicates(d))
    return steps


def run_safe_steps(df: pd.DataFrame, steps: list[Step], keep: set[str] | None = None) -> list[OpResult]:
    """Run the chosen steps in order and return each result."""
    results = []
    for step in steps:
        if keep is not None and step.key not in keep:
            continue
        if step.column and step.column not in df.columns:
            continue  # its column was to be renamed by a step the user skipped
        result = step.run(df)
        results.append(result)
        df = result.df
    return results


# --------------------------------------------------------------------------- suggestions
@dataclass
class Option:
    label: str
    run: Callable[[pd.DataFrame], OpResult] | None  # None = leave as is


@dataclass
class Suggestion:
    title: str
    why: str
    options: list[Option]
    default: int = 0
    rows: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    columns: list[str] = field(default_factory=list)


LEAVE = Option("Leave as is", None)


def suggest(df: pd.DataFrame, issues: list[Issue], entity: str | None = None, time: str | None = None) -> list[Suggestion]:
    """Turn findings that need judgement into choices. The default never deletes data."""
    out: list[Suggestion] = []

    def to_missing(col: str, positions: np.ndarray) -> Callable[[pd.DataFrame], OpResult]:
        labels = df.index[positions]

        def run(d: pd.DataFrame) -> OpResult:
            mask = d.index.isin(labels)
            code = f"df[{col!r}] = df[{col!r}].mask(df.index.isin({list(map(int, labels))!r}))"
            return OpResult(ops._with(d, **{col: d[col].mask(mask)}), f"Set {int(mask.sum()):,} value(s) of {col} to missing.",
                            code, [col])
        return run

    def remove(positions: np.ndarray) -> Callable[[pd.DataFrame], OpResult]:
        labels = [int(i) for i in df.index[positions]]
        return lambda d: ops.drop_rows(d, labels)

    integer_labels = pd.api.types.is_integer_dtype(df.index.dtype) and df.index.is_unique
    for issue in issues:
        cols = issue.columns
        col = cols[0] if cols else ""
        listed_all = integer_labels and issue.count == len(issue.rows)
        if issue.check == "Missing values" and issue.details is not None:
            for name, n in zip(issue.details["column"], issue.details["missing"]):
                rows = np.flatnonzero(df[name].isna().to_numpy())[:2_000]
                options = [LEAVE, Option("Remove these rows", lambda d, c=name: ops.drop_missing(d, [c]))]
                if name not in (entity, time):
                    label = "Fill forward" + (f" within {entity}" if entity else "") + (f" by {time}" if time else "")
                    options.append(Option(label, lambda d, c=name: ops.fill_missing(d, [c], "forward fill", by=entity, order=time)))
                    if pd.api.types.is_numeric_dtype(df[name]) and not pd.api.types.is_bool_dtype(df[name]):
                        options.append(Option("Fill with the median" + (f" of its {entity}" if entity else ""),
                                              lambda d, c=name: ops.fill_missing(d, [c], "median", by=entity)))
                    elif column_kind(df[name]) == CATEGORICAL:
                        options.append(Option("Fill with 'unknown'", lambda d, c=name: ops.fill_missing(
                            ops.convert_type(d, c, "text").df if isinstance(d[c].dtype, pd.CategoricalDtype) else d,
                            [c], "fixed value", "unknown")))
                out.append(Suggestion(f"{name}: {n:,} missing values",
                                      f"{100 * n / len(df):.3g}% of rows. Filling invents data, so first ask why they are missing.",
                                      options, rows=rows, columns=[name]))
        elif issue.check in ("Empty columns", "Constant columns", "Duplicated columns"):
            targets = [cols[1]] if issue.check == "Duplicated columns" else cols
            out.append(Suggestion(f"{', '.join(targets[:3])}: {issue.check.lower()}", issue.message,
                                  [LEAVE, Option(f"Remove {', '.join(targets[:3])}", lambda d, t=targets: ops.drop_columns(d, t))],
                                  columns=cols))
        elif issue.check == "Saved row numbers":
            out.append(Suggestion(f"{', '.join(cols)}: only counts the rows", issue.message,
                                  [LEAVE, Option("Remove", lambda d, t=cols: ops.drop_columns(d, t))], columns=cols))
        elif issue.check == "Summary rows" and integer_labels:
            out.append(Suggestion(f"{issue.count:,} row(s) that are not data", issue.message, [Option("Remove these rows", remove(issue.rows)), LEAVE],
                                  rows=issue.rows, columns=cols))
        elif issue.check == "Placeholder for missing":
            values = issue.meta.get("values", [])
            out.append(Suggestion(f"{col}: {issue.count:,} placeholder value(s)", issue.message,
                                  [Option("Mark as missing", lambda d, c=col, v=values: ops.replace_values(d, c, {x: None for x in v})),
                                   LEAVE], rows=issue.rows, columns=cols))
        elif issue.check == "Duplicate rows" and not issue.meta.get("justified"):
            out.append(Suggestion(f"{issue.count:,} exact duplicate rows", issue.message,
                                  [LEAVE, Option("Keep the first copy", lambda d: ops.drop_duplicates(d))], rows=issue.rows))
        elif issue.check == "Copies hidden by an identifier" and issue.severity != "Good to know":
            rest = [c for c in df.columns if c not in issue.meta["ignored"]]
            out.append(Suggestion(f"{issue.count:,} copies with a new {', '.join(issue.meta['ignored'])}", issue.message,
                                  [LEAVE, Option("Keep the first of each", lambda d, r=rest: ops.drop_duplicates(d, r, "first"))],
                                  rows=issue.rows, columns=issue.meta["ignored"]))
        elif issue.check == "Unit errors":
            out.append(Suggestion(f"{col}: {issue.count:,} likely unit error(s)", f"{issue.message} {issue.examples}", [
                LEAVE, Option("Divide by the likely factor", lambda d, c=col, f=issue.meta["factors"]: ops.scale_values(d, c, f)),
                Option("Set to missing", to_missing(col, issue.rows))], rows=issue.rows, columns=cols))
        elif issue.check == "Duplicate identifiers":
            key = issue.meta["key"]
            out.append(Suggestion(f"{' + '.join(key)}: {issue.count:,} repeated key(s)", issue.message, [
                LEAVE, Option("Keep the first row per key", lambda d, k=key: ops.drop_duplicates(d, k, "first")),
                Option("Keep the last row per key", lambda d, k=key: ops.drop_duplicates(d, k, "last"))],
                rows=issue.rows, columns=key))
        elif issue.check == "Ambiguous dates":
            out.append(Suggestion(f"{col}: day or month first?", issue.message, [
                LEAVE, Option("Day first (31/12/2024)", lambda d, c=col: ops.convert_type(d, c, "datetime", dayfirst=True)),
                Option("Month first (12/31/2024)", lambda d, c=col: ops.convert_type(d, c, "datetime", dayfirst=False))],
                rows=issue.rows, columns=cols))
        elif issue.check == "Invalid data type" and issue.meta.get("to") in ("numeric", "datetime", "text") \
                and (issue.severity != "Likely error" or len(issue.rows)):
            target = {"numeric": "number"}.get(issue.meta["to"], issue.meta["to"])
            note = " (unreadable values become missing)" if len(issue.rows) and target != "text" else ""
            if any(i.check == "Ambiguous dates" and i.columns == cols for i in issues):
                continue
            out.append(Suggestion(f"{col}: convert to {target}", issue.message, [
                LEAVE, Option(f"Convert to {target}{note}", lambda d, c=col, t=target: ops.convert_type(d, c, t))],
                rows=issue.rows, columns=cols))
        elif issue.check == "Unexpected categories" and "mapping" in issue.meta:
            mapping = issue.meta["mapping"]
            out.append(Suggestion(f"{col}: possible typos", f"{issue.message} {issue.examples}", [
                LEAVE, Option("Merge into the common spelling", lambda d, c=col, m=mapping: ops.replace_values(d, c, m))],
                rows=issue.rows, columns=cols))
        elif issue.check == "Impossible values":
            options = [LEAVE]
            if listed_all:
                if len(cols) == 1:
                    options.append(Option("Set to missing", to_missing(col, issue.rows)))
                elif set(map(str.lower, cols)) == {"high", "low"}:
                    options.append(Option("Swap the two values", _swap(cols[0], cols[1])))
                elif len(cols) == 3:
                    options.append(Option(f"Set {col} to missing", to_missing(col, issue.rows)))
                options.append(Option("Remove these rows", remove(issue.rows)))
            out.append(Suggestion(f"{', '.join(cols)}: {issue.count:,} implausible value(s)", f"{issue.message} {issue.treatment}",
                                  options, rows=issue.rows, columns=cols))
        elif issue.check == "Outliers" and issue.severity != "Good to know":
            by = issue.meta.get("entity")
            out.append(Suggestion(f"{col}: {issue.count:,} extreme values", f"{issue.message} {issue.treatment}", [
                Option("Leave as is", None),
                Option("Add a flag column", lambda d, c=col, b=by: ops.handle_outliers(d, c, "flag", b)),
                Option("Set to missing", lambda d, c=col, b=by: ops.handle_outliers(d, c, "set missing", b)),
                Option("Cap at the fence (3 × IQR)", lambda d, c=col, b=by: ops.handle_outliers(d, c, "cap", b))],
                rows=issue.rows, columns=cols))
    return out


def _swap(high: str, low: str) -> Callable[[pd.DataFrame], OpResult]:
    def run(df: pd.DataFrame) -> OpResult:
        mask = (df[high] < df[low]).fillna(False).astype(bool)
        out = ops._with(df, **{high: df[high].mask(mask, df[low]), low: df[low].mask(mask, df[high])})
        code = (f"mask = (df[{high!r}] < df[{low!r}]).fillna(False).astype(bool)\n"
                f"df[{high!r}], df[{low!r}] = df[{high!r}].mask(mask, df[{low!r}]), df[{low!r}].mask(mask, df[{high!r}])")
        return OpResult(out, f"Swapped {high} and {low} in {int(mask.sum()):,} rows.", code, [high, low])
    return run
