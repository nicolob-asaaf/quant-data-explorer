"""Features that deserve a second look before they are used to predict a target.

The result is a list of things to check. A strong relation can be real, and a clean
result does not prove that nothing from the future slipped in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .operations import OperationError
from .parsing import _FALSE, _TRUE, as_datetime, holds_lists, infer_text_type, is_text, parse_numeric, safe_nunique
from .profiling import column_kind, find_time_columns
from .structure import publication

COPY, HIGH, AUC_HIGH, STEPS, MAX_ROWS = 0.99, 0.9, 0.95, 5, 200_000
COLUMNS = ["feature", "finding", "rows", "example", "why it matters", "what you can do"]
WHY = {
    "copy": "It may be the target under another name, or computed from it.",
    "future": "If it holds later values, it is not known when the prediction is made.",
    "high": "Real features are rarely this strong. It may be recorded after the outcome.",
    "gaps": "Being filled in may be a consequence of the outcome.",
}
DO = {
    "copy": "Check this: how is the column computed, and is it known before the target?",
    "future": "Check this: compare its timestamp with the date it was known. Shift it if needed.",
    "high": "Check this: ask when the value is recorded. Test the model without it.",
    "gaps": "Check this: find out when and why this column is filled in.",
}


def _numbers(s: pd.Series) -> pd.Series | None:
    """The column as floats, or None when it is not a number, yes/no or number stored as text."""
    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
        return s.astype("float64").replace([np.inf, -np.inf], np.nan)
    if is_text(s) and infer_text_type(s) == "numeric":
        return parse_numeric(s).values.astype("float64")
    return None


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 20:
        return 0.0
    a, b = a[ok], b[ok]
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _ranks(a: np.ndarray) -> np.ndarray:
    return pd.Series(a).rank().to_numpy()


def _strength(x: np.ndarray, y: np.ndarray) -> float:
    """The larger of Pearson and Spearman, in absolute terms."""
    ok = np.isfinite(x) & np.isfinite(y)
    return max(abs(_corr(x, y)), abs(_corr(_ranks(np.where(ok, x, np.nan)), _ranks(np.where(ok, y, np.nan)))))


def _auc(x: np.ndarray, yes: np.ndarray) -> float:
    """How well one column alone separates the two outcomes: 0.5 is nothing, 1 is perfect."""
    ok = np.isfinite(x)
    x, yes = x[ok], yes[ok]
    n1, n0 = int(yes.sum()), int((~yes).sum())
    if n1 < 10 or n0 < 10:
        return 0.5
    auc = (_ranks(x)[yes].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float(max(auc, 1 - auc))


def _purity(feature: pd.Series, target: np.ndarray) -> tuple[float, float]:
    """Share of rows explained by the most common target of each category, and without the feature."""
    codes = pd.factorize(feature, use_na_sentinel=False)[0]
    table = pd.crosstab(codes, target)
    return float(table.max(axis=1).sum() / table.to_numpy().sum()), float(table.sum(axis=0).max() / table.to_numpy().sum())


def binary_target(s: pd.Series) -> pd.Series | None:
    """The target as 0.0 and 1.0, or None when it does not have exactly two values.

    Yes/no and true/false are read as words. Of two other values the later one in the alphabet, or the larger, counts as 1.
    """
    if holds_lists(s) or pd.api.types.is_datetime64_any_dtype(s) or safe_nunique(s) != 2:
        return None
    values = s.dropna().unique().tolist()
    if is_text(s):
        words = {v: str(v).strip().lower() for v in values}
        if set(words.values()) & _TRUE and set(words.values()) & _FALSE:
            one = next(v for v, w in words.items() if w in _TRUE)
        else:
            one = max(values, key=str)
    else:
        one = max(values)
    return (s == one).astype("float64").where(s.notna()).astype("float64")


def is_binary(s: pd.Series) -> bool:
    """Does the column have exactly two values?"""
    return binary_target(s) is not None


def _signed_auc(x: np.ndarray, yes: np.ndarray, enough: int = 5) -> float:
    """Chance that a random 1 has a higher value than a random 0; ties count half. NaN with too few rows."""
    ok = np.isfinite(x)
    x, yes = x[ok], yes[ok]
    n1, n0 = int(yes.sum()), int((~yes).sum())
    if n1 < enough or n0 < enough:
        return float("nan")
    return float((_ranks(x)[yes].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _category_score(s: pd.Series, yes: np.ndarray, folds: int = 5) -> np.ndarray:
    """Share of ones per category, measured on the other rows only.

    Measured on itself, a column of unique texts would separate any target perfectly.
    """
    codes, uniques = pd.factorize(s, use_na_sentinel=True)
    size, base = len(uniques), yes.mean()
    fold = np.random.default_rng(0).permutation(len(s)) % folds
    score = np.full(len(s), np.nan)
    filled = codes >= 0
    ones, rows = np.bincount(codes[filled], yes[filled], size), np.bincount(codes[filled], minlength=size)
    for k in range(folds):
        here = filled & (fold == k)
        other_ones = ones - np.bincount(codes[here], yes[here], size)
        other_rows = rows - np.bincount(codes[here], minlength=size)
        score[here] = ((other_ones + base) / (other_rows + 1))[codes[here]]
    return score


def single_auc(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """AUC of every column alone against a 0/1 target, strongest first.

    Numbers and dates are used as they are, so below 0.5 means "lower for the ones".
    Categories are replaced by the share of ones in the other rows. Missing values are
    left out; whether a value is there at all is measured separately.
    """
    if not is_binary(df[target]):
        raise OperationError(f"The target '{target}' must be 0/1 or have exactly two values. Create one first, for example with d.create().")
    part = df[df[target].notna().to_numpy()]
    yes = binary_target(part[target]).to_numpy() == 1
    rows = []
    for col in part.columns:
        if col == target:
            continue
        s = part[col]
        x, how = _numbers(s), "value"
        if x is not None:
            values = x.to_numpy()
        elif pd.api.types.is_datetime64_any_dtype(s) or is_text(s) and infer_text_type(s) == "datetime":
            ts, how = as_datetime(s), "date"
            values = np.where(ts.notna(), (ts - pd.Timestamp("2000-01-01")).dt.total_seconds(), np.nan)
        else:
            values, how = _category_score(s.astype("string"), yes), "share of ones per category"
        there = s.notna().to_numpy()
        rows.append({"column": col, "AUC": round(_signed_auc(values, yes), 4),
                     "AUC of being filled in": round(_signed_auc(there.astype("float64"), yes), 4), "rows": int(there.sum()), "measured on": how})
    out = pd.DataFrame(rows, columns=["column", "AUC", "AUC of being filled in", "rows", "measured on"])
    strength = (out[["AUC", "AUC of being filled in"]] - 0.5).abs().max(axis=1)
    return out.loc[strength.sort_values(ascending=False, kind="stable").index].reset_index(drop=True)


def check_leaks(df: pd.DataFrame, target: str, time: str | None = None, entity: str | None = None) -> pd.DataFrame:
    """One row per feature worth checking. See :meth:`qde.Explorer.leaks`."""
    y_raw = df[target]
    if safe_nunique(y_raw) < 2:
        raise OperationError(f"'{target}' has only one value, so nothing can be compared with it.")
    part = df[y_raw.notna().to_numpy()]
    y_num = _numbers(part[target])
    binary = safe_nunique(part[target]) == 2
    if y_num is None or binary:
        if safe_nunique(part[target]) > 50:
            raise OperationError(f"'{target}' is text with many values. Convert it to a number or a few categories first.")
        labels = pd.factorize(part[target], sort=True)[0]
        y = labels.astype("float64")
    else:
        labels, y = None, y_num.to_numpy()

    order = group = None
    if time is not None:
        ts = as_datetime(part[time])
        if ts.isna().all():
            raise OperationError(f"No value in '{time}' could be read as a date.")
        group = pd.factorize(part[entity])[0] if entity else np.zeros(len(part), dtype=int)
        order = np.lexsort((np.arange(len(part)), ts.to_numpy(), group))
        order = order[ts.notna().to_numpy()[order]]
    pick = np.arange(len(part))
    if len(part) > MAX_ROWS:
        pick = np.sort(np.random.default_rng(0).choice(len(part), MAX_ROWS, replace=False))

    rows: list[tuple] = []

    def add(col: str, kind: str, finding: str, count: int, example: str) -> None:
        rows.append((col, finding, count, example, WHY[kind], DO[kind]))

    for col in part.columns:
        if col in (target, time, entity) or part[col].isna().all() or pd.api.types.is_datetime64_any_dtype(part[col]):
            continue
        s = part[col]
        first = s.first_valid_index()
        example = f"{col}={s[first] if s.index.is_unique else s.dropna().iloc[0]}, {target}={part[target][first] if s.index.is_unique else ''}"
        both = int(s.notna().sum())
        gaps = s.isna().to_numpy().astype("float64")
        if 0.01 < gaps.mean() < 0.99 and abs(_corr(gaps[pick], y[pick])) >= 0.8:
            add(col, "gaps", f"whether it is filled in follows the target (correlation {abs(_corr(gaps[pick], y[pick])):.2f})", int(gaps.sum()), example)
            continue
        if safe_nunique(s) < 2:
            continue
        numbers = _numbers(s)
        if numbers is None:
            unique = safe_nunique(s)
            if labels is None or unique > 50 or unique > 0.1 * len(s) or column_kind(s) == "text":
                continue
            explained, before = _purity(s.iloc[pick], labels[pick])
            if explained >= 0.99 and before < 0.97:
                add(col, "copy", f"its categories give the target in {100 * explained:.4g}% of rows", both, example)
            elif explained >= 0.95 and (explained - before) >= 0.5 * (1 - before):
                add(col, "high", f"its categories give the target in {100 * explained:.4g}% of rows ({100 * before:.4g}% without it)", both, example)
            continue
        x = numbers.to_numpy()
        strength = _strength(x[pick], y[pick]) if labels is None or binary else 0.0
        ahead = _future(x, y, order, group) if order is not None and (labels is None or binary) else None
        if ahead:
            add(col, "future", ahead, both, example)
        elif strength >= COPY:
            add(col, "copy", f"almost a copy of the target (correlation {strength:.4f})", both, example)
        elif binary and _auc(x[pick], y[pick] == 1) >= AUC_HIGH:
            add(col, "high", f"separates the two outcomes almost alone (AUC {_auc(x[pick], y[pick] == 1):.3f})", both, example)
        elif strength >= HIGH:
            add(col, "high", f"suspiciously high correlation with the target ({strength:.2f})", both, example)
    known = publication(part, [time, *find_time_columns(part)] if time else None)
    if known and known.published != target:
        rows.append((known.published, f"values are published up to {known.maximum} after {known.event}", len(known.delayed), "",
                     WHY["future"], f"Check this: join and split on {known.published}, not on {known.event}."))
    return pd.DataFrame(rows, columns=COLUMNS)


def _future(x: np.ndarray, y: np.ndarray, order: np.ndarray, group: np.ndarray) -> str | None:
    """Does the feature match a later target better than the current one?

    Levels that trend look related at every lag, so changes are compared as well.
    """
    x, y, g = x[order], y[order], group[order]
    n = len(x)
    if n < 40:
        return None

    def later(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        same = g[k:] == g[:-k] if k else np.ones(n, dtype=bool)
        return x[: n - k][same], y[k:][same], g[: n - k][same]

    varied = len(np.unique(y[np.isfinite(y)][:5_000])) > 10
    same = np.r_[False, g[1:] == g[:-1]]
    dx, dy = np.where(same, np.r_[np.nan, np.diff(x)], np.nan), np.where(same, np.r_[np.nan, np.diff(y)], np.nan)
    now_level, now_change = abs(_corr(x, y)), abs(_corr(dx, dy))
    for k in range(1, STEPS + 1):
        a, b, _ = later(k)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 20:
            continue
        steps = f"{k} step{'s' if k > 1 else ''}"
        equal = float(np.isclose(a[ok], b[ok], rtol=1e-9, atol=1e-12).mean())
        if varied and equal >= 0.95:
            return f"equals the target's future value, {steps} later, in {100 * equal:.4g}% of rows"
        inside = g[k:] == g[:-k]
        change = abs(_corr(dx[: n - k][inside], dy[k:][inside]))
        level = abs(_corr(a, b))
        if change >= HIGH and change > now_change + 0.2 and level >= HIGH:
            return f"moves with the target's future value, {steps} later (correlation of changes {change:.2f}, now {now_change:.2f})"
        if level >= HIGH and level > now_level + 0.2:
            return f"follows the target's future value, {steps} later (correlation {level:.2f}, now {now_level:.2f})"
    return None
