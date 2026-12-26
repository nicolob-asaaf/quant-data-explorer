"""Data manipulation as small pure functions.

Every operation takes a DataFrame and returns an :class:`OpResult` with the new
DataFrame, a sentence about what happened, and the equivalent pandas code.  The input
is never modified.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import plain
from .parsing import as_datetime, is_text, parse_boolean, parse_numeric, time_key


class OperationError(ValueError):
    """The operation cannot run with these settings; the message is meant for the user."""


@dataclass
class OpResult:
    df: pd.DataFrame
    message: str
    code: str
    columns: list[str] = field(default_factory=list)
    plain: str = ""  # the same step without qde helpers, when `code` uses one


def _need(df: pd.DataFrame, cols: list[str] | str | None) -> list[str]:
    cols = [cols] if isinstance(cols, str) else list(cols or [])
    unknown = [c for c in cols if c not in df.columns]
    if unknown:
        raise OperationError(f"Column(s) not in the dataset: {', '.join(map(str, unknown))}.")
    if not cols:
        raise OperationError("Choose at least one column.")
    return cols


def _with(df: pd.DataFrame, **columns: object) -> pd.DataFrame:
    """Copy that shares unchanged columns with the input, so history stays cheap."""
    out = df.copy(deep=False)
    for name, values in columns.items():
        out[name] = values
    return out


def _lit(value: object) -> str:
    """A Python literal for generated code."""
    if isinstance(value, (pd.Timestamp, dt.date, dt.datetime)):
        return f"pd.Timestamp({str(value)!r})"
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or (not isinstance(value, (str, list, tuple, dict)) and pd.isna(value)):
        return "None"
    if isinstance(value, float) and np.isinf(value):
        return f"float({str(value)!r})"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_lit(k)}: {_lit(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_lit(v) for v in value) + "]"
    return repr(value)


def coerce_like(value: object, s: pd.Series) -> object:
    """Turn text typed by the user into the type of the column it is compared with."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    try:
        if pd.api.types.is_bool_dtype(s):
            low = text.lower()
            if low not in ("true", "false", "1", "0", "yes", "no"):
                raise ValueError
            return low in ("true", "1", "yes")
        if pd.api.types.is_datetime64_any_dtype(s):
            stamp = pd.Timestamp(text)
            tz = getattr(s.dt, "tz", None)
            return stamp.tz_localize(tz) if tz is not None and stamp.tzinfo is None else stamp
        if pd.api.types.is_numeric_dtype(s):
            number = float(text.replace(",", ""))
            return int(number) if number.is_integer() else number
    except (ValueError, TypeError) as exc:
        raise OperationError(f"{value!r} does not fit column '{s.name}' ({s.dtype}).") from exc
    return value


# --------------------------------------------------------------------------- filtering
FILTER_OPS = ["=", "≠", ">", "≥", "<", "≤", "between", "is one of", "is not one of", "contains", "starts with",
              "is missing", "is not missing"]
_CMP = {"=": "==", "≠": "!=", ">": ">", "≥": ">=", "<": "<", "≤": "<="}


@dataclass
class Condition:
    column: str
    op: str
    value: object = None
    value2: object = None


def condition_mask(df: pd.DataFrame, c: Condition) -> tuple[pd.Series, str]:
    """Boolean mask and code for one condition. Missing values never match a comparison."""
    _need(df, c.column)
    s, ref = df[c.column], f"df[{c.column!r}]"
    if c.op == "is missing":
        return s.isna(), f"{ref}.isna()"
    if c.op == "is not missing":
        return s.notna(), f"{ref}.notna()"
    if c.op in ("is one of", "is not one of"):
        values = c.value if isinstance(c.value, (list, tuple)) else [v for v in str(c.value or "").split(",") if v.strip()]
        values = [coerce_like(v.strip() if isinstance(v, str) and not isinstance(c.value, (list, tuple)) else v, s)
                  for v in values]
        mask, code = s.isin(values), f"{ref}.isin({_lit(values)})"
        return (mask, code) if c.op == "is one of" else (~mask, f"~{code}")
    if c.op in ("contains", "starts with"):
        method = "contains" if c.op == "contains" else "startswith"
        text = s.astype("string").str
        if method == "contains":
            return (text.contains(str(c.value), case=False, regex=False).fillna(False).astype(bool),
                    f"{ref}.astype('string').str.contains({str(c.value)!r}, case=False, regex=False).fillna(False).astype(bool)")
        return (text.startswith(str(c.value)).fillna(False).astype(bool),
                f"{ref}.astype('string').str.startswith({str(c.value)!r}).fillna(False).astype(bool)")
    if c.value is None or c.value == "":
        raise OperationError(f"Enter a value to compare '{c.column}' with.")
    value = coerce_like(c.value, s)
    try:
        if c.op == "between":
            if c.value2 is None or c.value2 == "":
                raise OperationError(f"Enter both limits for '{c.column}'.")
            high = coerce_like(c.value2, s)
            mask, code = s.between(value, high), f"{ref}.between({_lit(value)}, {_lit(high)})"
        else:
            symbol = _CMP[c.op]
            mask = {"==": s.eq, "!=": s.ne, ">": s.gt, ">=": s.ge, "<": s.lt, "<=": s.le}[symbol](value)
            code = f"({ref} {symbol} {_lit(value)})"
            if symbol == "!=":
                mask, code = mask & s.notna(), f"({code} & {ref}.notna())"
    except TypeError as exc:
        raise OperationError(f"Cannot compare '{c.column}' ({s.dtype}) with {c.value!r}. "
                             "Convert the column type first.") from exc
    if mask.dtype != bool:
        mask, code = mask.fillna(False).astype(bool), f"{code}.fillna(False).astype(bool)"
    return mask, code


def filter_rows(df: pd.DataFrame, conditions: list[Condition], match: str = "all", drop: bool = False) -> OpResult:
    """Keep rows that match all/any conditions, or remove them with ``drop=True``."""
    if not conditions:
        raise OperationError("Add at least one condition.")
    masks, codes = zip(*(condition_mask(df, c) for c in conditions))
    mask = masks[0]
    for m in masks[1:]:
        mask = (mask & m) if match == "all" else (mask | m)
    joined = (" & " if match == "all" else " | ").join(codes)
    out = df[~mask] if drop else df[mask]
    code = f"df = df[~({joined})]" if drop else f"df = df[{joined}]"
    return OpResult(out, f"Kept {len(out):,} of {len(df):,} rows.", code, [c.column for c in conditions])


def query(df: pd.DataFrame, expression: str) -> OpResult:
    """Filter with a pandas query such as ``close > 100 and ticker == "ALFA"``."""
    if not expression.strip():
        raise OperationError("Enter an expression.")
    if "@" in expression:
        raise OperationError("Python variables (@name) are not available here.")
    try:
        out = df.query(expression, engine="python")
    except Exception as exc:  # pandas surfaces many parser and evaluation errors here
        raise OperationError(f"Could not evaluate the filter: {exc}") from exc
    if not isinstance(out, pd.DataFrame):
        raise OperationError("The expression must be true or false for each row.")
    return OpResult(out, f"Kept {len(out):,} of {len(df):,} rows.", f"df = df.query({expression!r}, engine='python')")


# --------------------------------------------------------------------------- columns
def select_columns(df: pd.DataFrame, columns: list[str]) -> OpResult:
    cols = _need(df, columns)
    return OpResult(df[cols], f"Kept {len(cols)} of {df.shape[1]} columns.", f"df = df[{cols!r}]", cols)


def drop_columns(df: pd.DataFrame, columns: list[str]) -> OpResult:
    cols = _need(df, columns)
    if len(cols) == df.shape[1]:
        raise OperationError("This would remove every column.")
    return OpResult(df.drop(columns=cols), f"Removed {len(cols)} column(s): {', '.join(cols)}.",
                    f"df = df.drop(columns={cols!r})", cols)


def rename_columns(df: pd.DataFrame, mapping: dict[str, str]) -> OpResult:
    mapping = {k: v.strip() for k, v in mapping.items() if v and v.strip() and v.strip() != k}
    _need(df, list(mapping))
    names = [mapping.get(c, c) for c in df.columns]
    if len(set(names)) < len(names):
        raise OperationError("Two columns would end up with the same name.")
    return OpResult(df.rename(columns=mapping), "Renamed " + ", ".join(f"{k} → {v}" for k, v in mapping.items()) + ".",
                    f"df = df.rename(columns={mapping!r})", list(mapping))


def sort_rows(df: pd.DataFrame, by: list[str], ascending: bool | list[bool] = True) -> OpResult:
    cols = _need(df, by)
    try:
        out = df.sort_values(cols, ascending=ascending, kind="stable", key=time_key)
    except TypeError as exc:
        raise OperationError("The column mixes types that cannot be ordered. Convert it first.") from exc
    return OpResult(out, f"Sorted by {', '.join(cols)}.",
                    f"df = df.sort_values({cols!r}, ascending={ascending!r}, kind='stable', key=time_key)", cols,
                    plain.sorting(df, cols, ascending))


def create_column(df: pd.DataFrame, name: str, expression: str) -> OpResult:
    """New column from an expression over other columns, e.g. ``(high - low) / close``."""
    name = name.strip()
    if not name or not expression.strip():
        raise OperationError("Enter a name and an expression.")
    if "@" in expression:
        raise OperationError("Python variables (@name) are not available here.")
    try:
        values = df.eval(expression, engine="python")
    except Exception as exc:
        raise OperationError(f"Could not evaluate the expression: {exc}") from exc
    if isinstance(values, pd.DataFrame) or values is None:
        raise OperationError("Write only the right-hand side, without '='.")
    verb = "Replaced" if name in df.columns else "Created"
    return OpResult(_with(df, **{name: values}), f"{verb} {name} = {expression}.",
                    f"df[{name!r}] = df.eval({expression!r}, engine='python')", [name])


# --------------------------------------------------------------------------- transformations
_SIMPLE: dict[str, tuple[Callable[[pd.Series], pd.Series], str, str]] = {
    "absolute value": (lambda s: s.abs(), "{s}.abs()", "abs"),
    "natural log": (lambda s: np.log(s.where(s > 0)), "np.log({s}.where({s} > 0))", "log"),
    "z-score": (lambda s: (s - s.mean()) / s.std(), "({s} - {s}.mean()) / {s}.std()", "z"),
    "round to 2 decimals": (lambda s: s.round(2), "{s}.round(2)", "round"),
    "UPPER CASE": (lambda s: s.str.upper(), "{s}.str.upper()", "upper"),
    "lower case": (lambda s: s.str.lower(), "{s}.str.lower()", "lower"),
    "trim spaces": (lambda s: s.str.strip(), "{s}.str.strip()", "trim"),
    "year": (lambda s: s.dt.year, "{s}.dt.year", "year"),
    "month": (lambda s: s.dt.month, "{s}.dt.month", "month"),
    "weekday": (lambda s: s.dt.day_name(), "{s}.dt.day_name()", "weekday"),
    "date without time": (lambda s: s.dt.normalize(), "{s}.dt.normalize()", "day"),
}
_ORDERED: dict[str, tuple[str, dict, str]] = {
    "difference from previous": ("diff", {}, "diff"),
    "% change from previous": ("pct_change", {"fill_method": None}, "pct_change"),
    "previous value": ("shift", {}, "prev"),
    "cumulative sum": ("cumsum", {}, "cumsum"),
    "rank": ("rank", {}, "rank"),
}
TRANSFORMS = {
    "numeric": ["difference from previous", "% change from previous", "previous value", "cumulative sum", "rank",
                "natural log", "absolute value", "z-score", "round to 2 decimals"],
    "text": ["trim spaces", "UPPER CASE", "lower case"],
    "datetime": ["year", "month", "weekday", "date without time", "difference from previous"],
}


def transform(df: pd.DataFrame, column: str, how: str, by: str | None = None, order: str | None = None,
              name: str | None = None) -> OpResult:
    """Add a transformed copy of ``column``.

    Row-to-row transforms run inside each ``by`` group, in ``order`` order; the row
    order of the data itself does not change.
    """
    _need(df, [c for c in (column, by, order) if c])
    s = df[column]
    if how in _SIMPLE:
        fn, template, suffix = _SIMPLE[how]
        try:
            values = fn(s)
        except (AttributeError, TypeError) as exc:
            raise OperationError(f"'{how}' does not apply to '{column}' ({s.dtype}).") from exc
        code = template.format(s=f"df[{column!r}]")
    elif how in _ORDERED:
        method, kwargs, suffix = _ORDERED[how]
        ordered = df.sort_values(order, kind="stable", key=time_key) if order else df
        code = f"df.sort_values({order!r}, kind='stable', key=time_key)" if order else "df"
        source: object = ordered.groupby(by, observed=True)[column] if by else ordered[column]
        code += f".groupby({by!r}, observed=True)[{column!r}]" if by else f"[{column!r}]"
        try:
            values = getattr(source, method)(**kwargs)
        except TypeError as exc:
            raise OperationError(f"'{how}' does not apply to '{column}' ({s.dtype}).") from exc
        call = f".{method}({', '.join(f'{k}={v}' for k, v in kwargs.items())})"
        first, rows = plain.ordered(df, order)
        simple = rows + (f".groupby({by!r}, observed=True)[{column!r}]" if by else f"[{column!r}]") + call
        code += call
        if not df.index.is_unique:
            raise OperationError("Row labels repeat; save the data as a new dataset first.")
    else:
        raise OperationError(f"Unknown transformation: {how}.")
    new = (name or "").strip() or f"{column}_{suffix}"
    context = (f" within {by}" if by and how in _ORDERED else "") + (f", ordered by {order}" if order and how in _ORDERED else "")
    return OpResult(_with(df, **{new: values}), f"Added {new}: {how} of {column}{context}.", f"df[{new!r}] = {code}", [new],
                    f"{first}df[{new!r}] = {simple}" if how in _ORDERED else "")


# --------------------------------------------------------------------------- types and values
CONVERT_TO = ["number", "datetime", "text", "category", "boolean", "integer"]


def convert_type(df: pd.DataFrame, column: str, to: str, dayfirst: bool | None = None) -> OpResult:
    """Convert a column. Values that cannot be read become missing, and are counted."""
    _need(df, column)
    s = df[column]
    before = int(s.isna().sum())
    code, simple = f"df[{column!r}] = ", ""
    if to in ("number", "integer"):
        if is_text(s):
            values, call = parse_numeric(s).values, f"parse_numeric(df[{column!r}]).values"
        elif pd.api.types.is_datetime64_any_dtype(s):
            raise OperationError("Dates cannot be converted to numbers here. Extract the year or month instead.")
        else:
            values, call = pd.to_numeric(s, errors="coerce"), f"pd.to_numeric(df[{column!r}], errors='coerce')"
        if to == "integer":
            real = values.dropna().astype("float64")
            if not np.isfinite(real).all() or (real != real.round()).any():
                raise OperationError(f"'{column}' has decimals or infinite values, so it cannot become an integer.")
            values, call = values.astype("Int64"), f"{call}.astype('Int64')"
        if is_text(s):
            simple = plain.numbers(s, values)
        code += call
    elif to == "datetime":
        values = as_datetime(s, dayfirst=dayfirst)
        code += f"as_datetime(df[{column!r}], dayfirst={dayfirst})"
        if s.notna().any() and values.notna().any():
            simple = plain.dates(s, dayfirst)
        if s.notna().any() and values.isna().all():
            raise OperationError(f"No value in '{column}' could be read as a date.")
    elif to == "text":
        values, code = s.astype("string"), code + f"df[{column!r}].astype('string')"
    elif to == "category":
        values, code = s.astype("category"), code + f"df[{column!r}].astype('category')"
    elif to == "boolean":
        if pd.api.types.is_numeric_dtype(s):
            if not s.dropna().isin([0, 1]).all():
                raise OperationError(f"'{column}' has values other than 0 and 1.")
            values, code = s.astype("boolean"), code + f"df[{column!r}].astype('boolean')"
        else:
            parsed = parse_boolean(s)
            if parsed is None:
                raise OperationError(f"'{column}' is not a plain yes/no or true/false column.")
            values, code = parsed, code + f"parse_boolean(df[{column!r}])"
            simple = plain.booleans(s, values)
    else:
        raise OperationError(f"Unknown type: {to}.")
    lost = int(values.isna().sum()) - before
    note = f" {lost:,} value(s) could not be read and are now missing." if lost > 0 else ""
    return OpResult(_with(df, **{column: values}), f"Converted {column} from {s.dtype} to {values.dtype}.{note}", code, [column], simple)


def replace_values(df: pd.DataFrame, column: str, mapping: dict[object, object]) -> OpResult:
    """Replace whole cell values. Map to ``None`` to make them missing."""
    _need(df, column)
    s = df[column]
    if not mapping:
        raise OperationError("Enter the value to replace.")
    fixed = {coerce_like(k, s): (None if v is None else coerce_like(v, s)) for k, v in mapping.items()}
    hit = s.isin(list(fixed))
    gone = [k for k, v in fixed.items() if v is None]
    swap = {k: v for k, v in fixed.items() if v is not None}
    values, code = s, []
    if swap:
        if isinstance(s.dtype, pd.CategoricalDtype):
            values = values.astype(object)
            code.append(f"df[{column!r}] = df[{column!r}].astype(object)")
        values = values.replace(swap)
        code.append(f"df[{column!r}] = df[{column!r}].replace({_lit(swap)})")
    if gone:
        values = values.mask(s.isin(gone))
        code.insert(0, f"df[{column!r}] = df[{column!r}].mask(df[{column!r}].isin({_lit(gone)}))")
    shown = ", ".join(f"{k!r} → {'missing' if v is None else repr(v)}" for k, v in list(fixed.items())[:4])
    return OpResult(_with(df, **{column: values}), f"Replaced {int(hit.sum()):,} value(s) in {column}: {shown}.",
                    "\n".join(code), [column])


FILL_METHODS = ["forward fill", "backward fill", "median", "mean", "most common", "fixed value", "interpolate"]


def fill_missing(df: pd.DataFrame, columns: list[str], method: str, value: object = None, by: str | None = None,
                 order: str | None = None) -> OpResult:
    """Fill gaps. Directional methods work within ``by`` and in ``order`` order."""
    cols = _need(df, columns)
    _need(df, [c for c in (by, order) if c] or cols)
    if not df.index.is_unique:
        raise OperationError("Row labels repeat; save the data as a new dataset first.")
    out, codes, filled = df.copy(deep=False), [], 0
    simple: list[str] = []
    first, rows = plain.ordered(df, order if method in ("forward fill", "backward fill", "interpolate") else None)
    directional = {"forward fill": "ffill", "backward fill": "bfill"}
    for col in cols:
        if col in (by, order):
            raise OperationError(f"'{col}' is used for grouping or ordering and cannot be filled at the same time.")
        s, ref = df[col], f"df[{col!r}]"
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if method in directional:
            ordered = df.sort_values(order, kind="stable", key=time_key) if order else df
            code = f"df.sort_values({order!r}, kind='stable', key=time_key)" if order else "df"
            source = ordered.groupby(by, observed=True)[col] if by else ordered[col]
            code += f".groupby({by!r}, observed=True)[{col!r}]" if by else f"[{col!r}]"
            values, code = getattr(source, directional[method])(), f"{code}.{directional[method]}()"
        elif method in ("median", "mean", "interpolate"):
            if not numeric:
                raise OperationError(f"'{method}' needs a numeric column; '{col}' is {s.dtype}.")
            if method == "interpolate":
                ordered = df.sort_values(order, kind="stable", key=time_key) if order else df
                base = f"df.sort_values({order!r}, kind='stable', key=time_key)" if order else "df"
                if by:
                    values = ordered.groupby(by, observed=True)[col].transform(lambda x: x.interpolate(limit_area="inside"))
                    code = (f"{base}.groupby({by!r}, observed=True)[{col!r}]"
                            ".transform(lambda x: x.interpolate(limit_area='inside'))")
                else:
                    values = ordered[col].interpolate(limit_area="inside")
                    code = f"{base}[{col!r}].interpolate(limit_area='inside')"
            elif by:
                level = df.groupby(by, observed=True)[col].transform(method)
                values = s.astype("float64").fillna(level)
                code = f"{ref}.astype('float64').fillna(df.groupby({by!r}, observed=True)[{col!r}].transform({method!r}))"
            else:
                values = s.astype("float64").fillna(getattr(s, method)())
                code = f"{ref}.astype('float64').fillna({ref}.{method}())"
        elif method == "most common":
            modes = s.mode()
            if modes.empty:
                raise OperationError(f"'{col}' has no values to take the most common one from.")
            values, code = s.fillna(modes.iloc[0]), f"{ref}.fillna({ref}.mode().iloc[0])"
        elif method == "fixed value":
            if value is None or value == "":
                raise OperationError("Enter the value to fill with.")
            typed = coerce_like(value, s)
            if isinstance(s.dtype, pd.CategoricalDtype) and typed not in s.cat.categories:
                raise OperationError(f"{typed!r} is not one of the categories of '{col}'. Convert it to text first.")
            values, code = s.fillna(typed), f"{ref}.fillna({_lit(typed)})"
        else:
            raise OperationError(f"Unknown method: {method}.")
        out[col] = values
        codes.append(f"{ref} = {code}")
        simple.append(f"{ref} = {code}".replace(f"df.sort_values({order!r}, kind='stable', key=time_key)", rows))
        filled += int(s.isna().sum() - out[col].isna().sum())
    left = int(out[cols].isna().sum().sum())
    same = first + "\n".join(simple)
    context = (f" within {by}" if by else "") + (f", ordered by {order}" if order else "")
    return OpResult(out, f"Filled {filled:,} missing value(s) in {', '.join(cols)} using {method}{context}. "
                         f"{left:,} remain missing.", "\n".join(codes), cols, same)


def drop_missing(df: pd.DataFrame, columns: list[str], how: str = "any") -> OpResult:
    cols = _need(df, columns)
    out = df.dropna(subset=cols, how=how)
    return OpResult(out, f"Removed {len(df) - len(out):,} rows with missing values in {', '.join(cols)}.",
                    f"df = df.dropna(subset={cols!r}, how={how!r})", cols)


def drop_duplicates(df: pd.DataFrame, columns: list[str] | None = None, keep: str = "first") -> OpResult:
    cols = _need(df, columns) if columns else None
    try:
        out = df.drop_duplicates(subset=cols, keep=keep)
    except TypeError as exc:
        raise OperationError("Some cells hold lists or dictionaries, which cannot be compared.") from exc
    scope = f"on {', '.join(cols)}" if cols else "across all columns"
    return OpResult(out, f"Removed {len(df) - len(out):,} duplicate rows {scope}, keeping the {keep}.",
                    f"df = df.drop_duplicates(subset={cols!r}, keep={keep!r})", cols or [])


def drop_rows(df: pd.DataFrame, labels: list[int]) -> OpResult:
    """Remove rows by their row number (index label)."""
    known = [i for i in dict.fromkeys(labels) if i in df.index]
    if not known:
        raise OperationError("None of these row numbers exist in the data.")
    out = df.drop(index=known)
    return OpResult(out, f"Removed {len(df) - len(out):,} rows by row number.", f"df = df.drop(index={known!r})")


def scale_values(df: pd.DataFrame, column: str, factors: dict[int, float]) -> OpResult:
    """Divide single values, given by row label, by their factor: the correction of a unit error."""
    _need(df, column)
    factors = {k: f for k, f in factors.items() if k in df.index}
    if not factors:
        raise OperationError(f"There is nothing to correct in '{column}'.")
    if not df.index.is_unique:
        raise OperationError("Row labels repeat; save the data as a new dataset first.")
    groups: dict[float, list] = {}
    for label, factor in factors.items():
        groups.setdefault(float(factor), []).append(label.item() if isinstance(label, np.generic) else label)
    values = df[column].astype("float64").copy()
    code = [f"df[{column!r}] = df[{column!r}].astype('float64')"]
    for factor, labels in groups.items():
        by = 1 / factor if factor < 1 else factor
        values.loc[labels] = values.loc[labels] * round(by) if factor < 1 else values.loc[labels] / round(by)
        code.append(f"df.loc[{labels!r}, {column!r}] {'*' if factor < 1 else '/'}= {round(by)}")
    shown = ", ".join(f"{len(v)} by {'×' if f < 1 else '÷'}{round(1 / f if f < 1 else f)}" for f, v in groups.items())
    return OpResult(_with(df, **{column: values}), f"Corrected {len(factors):,} unit error(s) in {column}: {shown}.", "\n".join(code), [column])


def handle_outliers(df: pd.DataFrame, column: str, action: str, by: str | None = None, k: float = 3.0) -> OpResult:
    """'flag', 'set missing' or 'cap' values beyond ``k`` interquartile ranges."""
    from .quality import outlier_bounds

    _need(df, [c for c in (column, by) if c])
    s = df[column].astype("float64")
    lo, hi = outlier_bounds(df[column], df[by] if by else None, k)
    mask = ((s < lo) | (s > hi)) & (hi > lo)
    call = f"outlier_bounds(df[{column!r}], {f'df[{by!r}]' if by else None}, {k})"
    head = (f"lo, hi = {call}\nmask = ((df[{column!r}].astype('float64') < lo) | "
            f"(df[{column!r}].astype('float64') > hi)) & (hi > lo)\n")
    count, where = int(mask.sum()), f" within {by}" if by else ""
    simple = plain.fences(df[column], by, k) + "\n"
    if action == "flag":
        name = f"{column}_outlier"
        return OpResult(_with(df, **{name: mask}), f"Added {name}, true for {count:,} rows{where}. No value changed.",
                        head + f"df[{name!r}] = mask", [name], simple + f"df[{name!r}] = mask")
    if action == "set missing":
        return OpResult(_with(df, **{column: df[column].mask(mask)}), f"Set {count:,} extreme values of {column}{where} to missing.",
                        head + f"df[{column!r}] = df[{column!r}].mask(mask)", [column],
                        simple + f"df[{column!r}] = df[{column!r}].mask(mask)")
    if action == "cap":
        capped = s.where(~mask, np.where(s < lo, lo, hi))
        return OpResult(_with(df, **{column: capped}), f"Capped {count:,} extreme values of {column}{where}.",
                        head + f"s = df[{column!r}].astype('float64')\ndf[{column!r}] = s.where(~mask, np.where(s < lo, lo, hi))",
                        [column], simple + f"df[{column!r}] = values.where(~mask, np.where(values < low, low, high))")
    raise OperationError(f"Unknown action: {action}.")


# --------------------------------------------------------------------------- group, pivot, reshape, combine
AGGREGATIONS = ["count", "sum", "mean", "median", "min", "max", "std", "nunique", "first", "last"]
_NEEDS_NUMBERS = {"sum", "mean", "median", "std"}
MAX_CELLS = 50_000_000


def _check_agg(df: pd.DataFrame, columns: list[str], funcs: list[str]) -> None:
    for col in columns:
        bad = [f for f in funcs if f in _NEEDS_NUMBERS] if not pd.api.types.is_numeric_dtype(df[col]) else []
        if bad:
            raise OperationError(f"'{col}' is not numeric, so {', '.join(bad)} cannot be computed. "
                                 "Use count, nunique, min, max, first or last.")


def group_aggregate(df: pd.DataFrame, by: list[str], values: list[str], funcs: list[str],
                    period: str | None = None, time_col: str | None = None) -> OpResult:
    """Group and aggregate. ``period`` ('D', 'W', 'M', 'Q', 'Y') buckets ``time_col`` first."""
    keys = _need(df, by)
    if not values:
        out = df.groupby(keys, observed=True, dropna=False).size().reset_index(name="rows")
        return OpResult(out, f"Counted rows in {len(out):,} groups.",
                        f"df = df.groupby({keys!r}, observed=True, dropna=False).size().reset_index(name='rows')", keys)
    _need(df, values)
    if not funcs:
        raise OperationError("Choose at least one aggregation.")
    overlap = set(values) & set(keys)
    if overlap:
        raise OperationError(f"{', '.join(overlap)} cannot be both a group and a value.")
    _check_agg(df, values, funcs)
    source, code = df, ""
    if period and time_col:
        if time_col not in keys:
            raise OperationError("The time column must be one of the grouping columns.")
        source = _with(df, **{time_col: as_datetime(df[time_col]).dt.to_period(period).dt.start_time})
        code = f"df[{time_col!r}] = as_datetime(df[{time_col!r}]).dt.to_period({period!r}).dt.start_time\n"
    spec = {f"{v}_{f}": (v, f) for v in values for f in funcs}
    out = source.groupby(keys, observed=True, dropna=False).agg(**spec).reset_index()
    args = ", ".join(f"{k!r}: {v!r}" for k, v in spec.items())
    return OpResult(out, f"{len(df):,} rows became {len(out):,} groups.",
                    f"{code}df = df.groupby({keys!r}, observed=True, dropna=False).agg(**{{{args}}}).reset_index()", keys)


def pivot(df: pd.DataFrame, index: list[str], columns: str, values: str, func: str = "mean") -> OpResult:
    """Pivot table: one row per ``index``, one column per value of ``columns``."""
    _need(df, [*index, columns, values])
    if not index:
        raise OperationError("Choose at least one row field.")
    if len({*index, columns, values}) < len(index) + 2:
        raise OperationError("Rows, columns and values must be different columns.")
    _check_agg(df, [values], [func])
    width = int(df[columns].nunique())
    if width > 1_000:
        raise OperationError(f"'{columns}' has {width:,} distinct values, which is too many for columns.")
    if width * len(df[index].drop_duplicates()) > MAX_CELLS:
        raise OperationError("The pivot table would be too large. Filter or aggregate first.")
    wide = df.pivot_table(index=index, columns=columns, values=values, aggfunc=func, observed=True)
    wide.columns = [str(c) for c in wide.columns]
    clash = set(wide.columns) & set(index)
    if clash:
        raise OperationError(f"A value of '{columns}' has the same name as a row field: {', '.join(clash)}.")
    out = wide.reset_index()
    dup = int(df.duplicated([*index, columns]).sum())
    note = f" {dup:,} rows shared a cell and were combined with {func}." if dup else ""
    return OpResult(out, f"{len(out):,} rows × {width} value columns.{note}",
                    f"df = df.pivot_table(index={index!r}, columns={columns!r}, values={values!r}, aggfunc={func!r}, "
                    "observed=True)\ndf.columns = [str(c) for c in df.columns]\ndf = df.reset_index()", [*index, columns, values])


def unpivot(df: pd.DataFrame, id_columns: list[str], value_columns: list[str], var_name: str = "variable",
            value_name: str = "value") -> OpResult:
    """Wide to long (melt)."""
    values = _need(df, value_columns)
    ids = _need(df, id_columns) if id_columns else []
    if set(ids) & set(values):
        raise OperationError("A column cannot be both an identifier and a value.")
    if len(df) * len(values) * (len(ids) + 2) > MAX_CELLS:
        raise OperationError("The result would be too large. Choose fewer value columns or filter first.")
    if var_name == value_name or {var_name, value_name} & set(ids):
        raise OperationError("The new column names must be different from each other and from the identifiers.")
    out = df.melt(id_vars=ids, value_vars=values, var_name=var_name, value_name=value_name)
    return OpResult(out, f"{len(df):,} rows × {len(values)} columns became {len(out):,} rows.",
                    f"df = df.melt(id_vars={ids!r}, value_vars={values!r}, var_name={var_name!r}, value_name={value_name!r})",
                    values)
