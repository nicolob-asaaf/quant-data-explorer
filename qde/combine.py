"""Work with several datasets: compare schemas, find join keys, check and run merges."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .operations import OperationError, OpResult
from .parsing import as_datetime, is_text, safe_nunique
from .profiling import NUMERIC, column_kind, find_time_columns
from .structure import publication
from .temporal import humanize

HOW = ["left", "inner", "right", "outer"]
MAX_RESULT_ROWS = 20_000_000


def _norm(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def _family(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_numeric_dtype(s):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "text"


def schema_comparison(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per column name, one column per dataset, and a status."""
    names = list(dict.fromkeys(c for df in tables.values() for c in df.columns))
    rows = []
    for col in names:
        present = {t: df[col] for t, df in tables.items() if col in df.columns}
        families = {_family(s) for s in present.values()}
        if len(present) < len(tables):
            status = f"only in {', '.join(present)}" if len(present) == 1 else f"in {len(present)} of {len(tables)}"
        else:
            status = "same type" if len(families) == 1 else "different types"
        if len(present) > 1 and len(families) > 1:
            status = "different types"
        rows.append({"column": col, "status": status, **{t: str(present[t].dtype) if t in present else "–" for t in tables}})
    return pd.DataFrame(rows)


def common_columns(tables: dict[str, pd.DataFrame]) -> list[str]:
    frames = list(tables.values())
    return [c for c in frames[0].columns if all(c in f.columns for f in frames[1:])] if frames else []


def date_ranges(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Range of every date column, and the window that all datasets share."""
    rows = []
    for name, df in tables.items():
        for col in find_time_columns(df):
            ts = as_datetime(df[col]).dropna()
            if len(ts):
                rows.append({"dataset": name, "column": col, "first": ts.min(), "last": ts.max(),
                             "distinct timestamps": ts.nunique()})
    return pd.DataFrame(rows)


def shared_window(ranges: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Overlap of the first date column of each dataset, or None without one."""
    if ranges.empty or ranges["dataset"].nunique() < 2:
        return None
    main = ranges.groupby("dataset", sort=False).first()
    start, end = main["first"].max(), main["last"].min()
    return (start, end) if start <= end else None


# --------------------------------------------------------------------------- join keys
def _keys(s: pd.Series) -> pd.Index:
    s = s.dropna()
    if _family(s) == "number":
        return pd.Index(s.astype("float64").unique())
    try:
        return pd.Index(s.unique())
    except TypeError:
        return pd.Index(s.astype(str).unique())


def join_key_candidates(left: pd.DataFrame, right: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    """Column pairs that could join two datasets, ranked by shared values, name and uniqueness."""
    rows = []
    right_values = {c: _keys(right[c]) for c in right.columns if not pd.api.types.is_float_dtype(right[c])}
    for a in left.columns:
        if pd.api.types.is_float_dtype(left[a]) or pd.api.types.is_bool_dtype(left[a]):
            continue
        va = _keys(left[a])
        for b, vb in right_values.items():
            same_name = _norm(a) == _norm(b)
            fa, fb = _family(left[a]), _family(right[b])
            if len(va) == 0 or len(vb) == 0 or fb == "bool":
                continue
            if fa != fb:
                if same_name:
                    rows.append({"left column": a, "right column": b, "left values matched %": 0.0,
                                 "right values matched %": 0.0, "unique in left": False, "unique in right": False,
                                 "note": f"types differ ({left[a].dtype} vs {right[b].dtype}); convert first", "_score": 0.5})
                continue
            if not same_name and (fa in ("number", "datetime") or min(len(va), len(vb)) < 3):
                continue  # numbers and dates overlap by accident too easily
            shared = len(va.intersection(vb))
            ma, mb = shared / len(va), shared / len(vb)
            if not same_name and max(ma, mb) < 0.3:
                continue
            ua, ub = len(va) == left[a].notna().sum(), len(vb) == right[b].notna().sum()
            score = max(ma, mb) + (0.5 if same_name else 0) + (0.3 if ua or ub else 0) + min(ma, mb)
            note = "same name, no shared values" if shared == 0 else ""
            rows.append({"left column": a, "right column": b, "left values matched %": round(100 * ma, 1),
                         "right values matched %": round(100 * mb, 1), "unique in left": bool(ua),
                         "unique in right": bool(ub), "note": note, "_score": score if shared else 0.1})
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values("_score", ascending=False, kind="stable")
    return out.drop(columns="_score").head(limit).reset_index(drop=True)


@dataclass
class MergeCheck:
    """What a merge would do, computed without running it."""

    relation: str
    rows: dict[str, int]
    left_rows: int
    right_rows: int
    left_unmatched: int
    right_unmatched: int
    left_duplicate_keys: int
    right_duplicate_keys: int
    left_null_keys: int
    right_null_keys: int
    warnings: list[str] = field(default_factory=list)
    left_only: pd.DataFrame = field(default_factory=pd.DataFrame)
    right_only: pd.DataFrame = field(default_factory=pd.DataFrame)
    duplicates: pd.DataFrame = field(default_factory=pd.DataFrame)
    blocking: bool = False

    def multiplication(self, how: str) -> float:
        base = {"left": self.left_rows, "right": self.right_rows}.get(how, max(self.left_rows, self.right_rows))
        return self.rows.get(how, 0) / base if base else 0.0


def check_merge(left: pd.DataFrame, right: pd.DataFrame, left_on: list[str], right_on: list[str]) -> MergeCheck:
    """Inspect a merge before running it. Predicted row counts are exact."""
    if not left_on or len(left_on) != len(right_on):
        raise OperationError("Choose the same number of key columns on both sides.")
    if len(set(left_on)) < len(left_on) or len(set(right_on)) < len(right_on):
        raise OperationError("A key column was chosen twice.")
    clash = [(a, b) for a, b in zip(left_on, right_on) if _family(left[a]) != _family(right[b])]
    if clash:
        pairs = "; ".join(f"{a} is {left[a].dtype}, {b} is {right[b].dtype}" for a, b in clash)
        return MergeCheck("not possible", {}, len(left), len(right), len(left), len(right), 0, 0, 0, 0,
                          [f"Key types differ ({pairs}). Convert one side under Manual cleaning, then try again."],
                          blocking=True)

    names = [f"k{i}" for i in range(len(left_on))]

    def key_counts(df: pd.DataFrame, on: list[str], label: str) -> pd.DataFrame:
        frame = pd.DataFrame({n: (df[c].astype(object) if isinstance(df[c].dtype, pd.CategoricalDtype) else df[c]).to_numpy()
                              for n, c in zip(names, on)})
        return frame.groupby(names, dropna=False).size().reset_index(name=label)

    lc, rc = key_counts(left, left_on, "l"), key_counts(right, right_on, "r")
    try:
        both = lc.merge(rc, on=names, how="outer")
    except (ValueError, TypeError) as exc:  # e.g. one side has a time zone
        raise OperationError(f"These keys cannot be matched: {exc}") from exc
    l, r = both["l"].fillna(0).to_numpy(dtype="int64"), both["r"].fillna(0).to_numpy(dtype="int64")
    matched = int((l * r).sum())
    left_un, right_un = int(l[r == 0].sum()), int(r[l == 0].sum())
    rows = {"inner": matched, "left": matched + left_un, "right": matched + right_un, "outer": matched + left_un + right_un}
    ldup, rdup = int((lc["l"] > 1).sum()), int((rc["r"] > 1).sum())
    relation = {(0, 0): "one-to-one", (1, 0): "many-to-one", (0, 1): "one-to-many",
                (1, 1): "many-to-many"}[(int(ldup > 0), int(rdup > 0))]
    both_many = int(((l > 1) & (r > 1)).sum())
    lnull, rnull = int(left[left_on].isna().any(axis=1).sum()), int(right[right_on].isna().any(axis=1).sum())
    check = MergeCheck(relation, rows, len(left), len(right), left_un, right_un, ldup, rdup, lnull, rnull)

    labels = dict(zip(names, left_on))
    check.left_only = both.loc[(l > 0) & (r == 0), [*names, "l"]].rename(columns={**labels, "l": "rows"}).head(200)
    check.right_only = both.loc[(r > 0) & (l == 0), [*names, "r"]].rename(
        columns={**dict(zip(names, right_on)), "r": "rows"}).head(200)
    multi = both.loc[r > 1] if relation != "many-to-one" else both.iloc[0:0]
    check.duplicates = multi.rename(columns={**labels, "l": "left rows", "r": "right rows"}).sort_values(
        "right rows", ascending=False).head(200)

    if both_many:
        check.warnings.append(f"Many-to-many: {both_many:,} key(s) repeat on both sides, so their rows are multiplied "
                              "with each other. Usually a key column is missing or one side needs aggregating first.")
    elif rdup and matched > len(left) - left_un:
        check.warnings.append(f"The right key is not unique ({rdup:,} repeated key(s)). The merge adds "
                              f"{matched - (len(left) - left_un):,} rows that were not in the left dataset.")
    if matched == 0:
        check.warnings.append("No key matches. " + (_format_hint(left, right, left_on, right_on) or
                              "Check that both columns describe the same thing."))
    else:
        if left_un:
            check.warnings.append(f"{left_un:,} left rows ({100 * left_un / len(left):.3g}%) have no match.")
        hint = _format_hint(left, right, left_on, right_on)
        if hint:
            check.warnings.append(hint)
    for frame, keys in ((left, left_on), (right, right_on)):
        known = publication(frame)
        if known and known.event in keys and known.published not in keys:
            check.warnings.append(f"{known.event} is not the date these values became known: {known.published} is up to {humanize(known.maximum)} later. "
                                  "This join uses the future. Join on it with pd.merge_asof instead; d.issues() shows the code.")
    if lnull and rnull:
        check.warnings.append("Both keys contain missing values. pandas matches missing with missing, which is rarely wanted.")
    elif lnull or rnull:
        check.warnings.append(f"Missing key values: {lnull:,} left, {rnull:,} right.")
    if max(rows.values()) > MAX_RESULT_ROWS:
        check.warnings.append(f"The result could reach {max(rows.values()):,} rows, which may not fit in memory.")
    return check


def _format_hint(left: pd.DataFrame, right: pd.DataFrame, left_on: list[str], right_on: list[str]) -> str:
    """Would trimming spaces and ignoring case match more text keys?"""
    for a, b in zip(left_on, right_on):
        if is_text(left[a]) and is_text(right[b]):
            va, vb = set(map(str, left[a].dropna().unique())), set(map(str, right[b].dropna().unique()))
            loose_b = {v.strip().casefold() for v in vb}
            extra = sorted(v for v in va - vb if v.strip().casefold() in loose_b)
            if extra:
                return (f"{len(extra):,} value(s) of {a} would match if spaces and capitals were ignored "
                        f"(for example {extra[0]!r}). Clean the key first.")
    return ""


def merge(left: pd.DataFrame, right: pd.DataFrame, left_on: list[str], right_on: list[str], how: str = "left",
          indicator: bool = False) -> OpResult:
    """Join two datasets after the checks of :func:`check_merge`."""
    if how not in HOW:
        raise OperationError(f"Unknown join: {how}.")
    check = check_merge(left, right, left_on, right_on)
    if check.blocking:
        raise OperationError(check.warnings[0])
    if check.rows[how] > MAX_RESULT_ROWS:
        raise OperationError(f"This join would create {check.rows[how]:,} rows. Add a key column or aggregate first.")
    extra = {"indicator": "merge_source"} if indicator else {}
    if "merge_source" in left.columns or "merge_source" in right.columns:
        extra = {}
    out = left.merge(right, left_on=left_on, right_on=right_on, how=how, suffixes=("", "_right"), **extra)
    code = (f"df = left.merge(right, left_on={left_on!r}, right_on={right_on!r}, how={how!r}, suffixes=('', '_right')"
            f"{', indicator=' + repr('merge_source') if extra else ''})")
    return OpResult(out, f"{how.capitalize()} join ({check.relation}): {len(left):,} × {len(right):,} → {len(out):,} rows.",
                    code, left_on)


def concat(tables: dict[str, pd.DataFrame], add_source: bool = True, only_common: bool = False) -> OpResult:
    """Stack datasets on top of each other."""
    if len(tables) < 2:
        raise OperationError("Choose at least two datasets.")
    schema = schema_comparison(tables)
    conflicts = schema.loc[schema["status"] == "different types", "column"].tolist()
    if only_common and not common_columns(tables):
        raise OperationError("The datasets have no column in common.")
    frames = [df.assign(source=name) if add_source else df for name, df in tables.items()]
    join = "inner" if only_common else "outer"
    out = pd.concat(frames, ignore_index=True, join=join, sort=False)
    partial = int((schema["status"].str.startswith(("only", "in "))).sum())
    notes = [f"Stacked {len(tables)} datasets into {len(out):,} rows."]
    if conflicts:
        notes.append(f"Types differ in {', '.join(conflicts)}, so those columns now mix types.")
    if partial and not only_common:
        notes.append(f"{partial} column(s) are not in every dataset and are missing for the others.")
    source = ".assign(source=name)" if add_source else ""
    return OpResult(out, " ".join(notes),
                    f"df = pd.concat([d{source} for name, d in datasets.items()], ignore_index=True, join={join!r}, sort=False)")


@dataclass
class DatasetDiff:
    only_left: pd.DataFrame
    only_right: pd.DataFrame
    changes: pd.DataFrame
    by_column: pd.DataFrame
    compared: int


def compare_datasets(left: pd.DataFrame, right: pd.DataFrame, on: list[str], tolerance: float = 1e-9) -> DatasetDiff:
    """Rows found in one dataset only, and values that differ for matching keys."""
    if not on:
        raise OperationError("Choose the key columns that identify a row.")
    for name, df in (("first", left), ("second", right)):
        repeated = int(df.duplicated(on).sum())
        if repeated:
            raise OperationError(f"The key is not unique in the {name} dataset ({repeated:,} repeats), so rows cannot be paired.")
    check = check_merge(left, right, on, on)
    if check.blocking:
        raise OperationError(check.warnings[0])
    both = left.merge(right, on=on, how="outer", suffixes=("", "__b"), indicator="_side")
    paired = both[both["_side"] == "both"]
    summary, changes = [], []
    for col in [c for c in left.columns if c in right.columns and c not in on]:
        a, b = paired[col], paired[f"{col}__b"]
        if column_kind(a) == NUMERIC and column_kind(b) == NUMERIC:
            x, y = a.astype("float64"), b.astype("float64")
            same = np.isclose(x, y, rtol=tolerance, atol=tolerance, equal_nan=True)
        else:
            same = ((a.astype("string") == b.astype("string")).fillna(False) | (a.isna() & b.isna())).to_numpy(dtype=bool)
        n = int((~same).sum())
        summary.append({"column": col, "different values": n, "% of matched rows": round(100 * n / max(len(paired), 1), 2)})
        if n:
            diff = paired.loc[~same, on].head(500).copy()
            diff.insert(len(on), "column", col)
            diff["first"], diff["second"] = a[~same].head(500).astype(str), b[~same].head(500).astype(str)
            changes.append(diff)
    left_cols = [c for c in left.columns]
    only_right = both.loc[both["_side"] == "right_only", on]
    return DatasetDiff(both.loc[both["_side"] == "left_only", left_cols], only_right,
                       pd.concat(changes, ignore_index=True) if changes else pd.DataFrame(),
                       pd.DataFrame(summary), len(paired))


def key_uniqueness(df: pd.DataFrame, columns: list[str]) -> tuple[int, int]:
    """(distinct keys, rows that repeat an earlier key)."""
    if not columns:
        return 0, 0
    distinct = safe_nunique(df[columns[0]]) if len(columns) == 1 else len(df[columns].drop_duplicates())
    return distinct, int(df.duplicated(columns).sum())
