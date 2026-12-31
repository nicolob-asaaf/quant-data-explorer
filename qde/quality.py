"""Data quality checks.

Each finding is one :class:`Issue` with a verdict that separates mistakes from
observations that are merely unusual:

* ``ERROR``  - almost certainly wrong (negative volume, high below low, "N/A" in a number column)
* ``REVIEW`` - could be wrong or could be real; needs a decision
* ``INFO``   - valid, but worth knowing before using the data

The *priority* says what to do about it: ``fix`` (there is one right thing to do),
``decide`` (it depends on what the data means) or ``just know``.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import plain, structure, temporal
from .parsing import (
    ENTITY_TOKENS, ID_TOKENS, NULL_TOKENS, SOFT_NULL_TOKENS, as_datetime, infer_text_type, is_id_name, is_identifier,
    holds_lists, is_period_number, is_row_number, is_saved_index, is_text, name_tokens,
    numeric_date_kind, parse_boolean, parse_datetime, parse_numeric, safe_nunique,
)
from .profiling import (
    CATEGORICAL, DATETIME, NUMERIC, TEXT, WIDE, duplicate_mask, find_entity_columns, find_time_columns, kinds, value_counts,
)

ERROR, REVIEW, INFO = "Likely error", "Needs review", "Good to know"
FIX, DECIDE, KNOW = "fix", "decide", "just know"
PRIORITY_ORDER = {FIX: 0, DECIDE: 1, KNOW: 2}
#: Why each kind of finding matters. Shown with every finding.
WHY = {
    "Missing values": "Averages and models silently skip or drop these rows.",
    "Empty columns": "They add nothing and make row-wise drops delete everything.",
    "Blank rows": "They count as observations but hold no information.",
    "Placeholder for missing": "The code is treated as a real number or category and distorts every statistic.",
    "Summary rows": "A total among the rows doubles sums, and a footer adds a missing value to every column.",
    "Rare categories": "A model learns little from a few rows, and a new sample may not have the value at all.",
    "Possible look-ahead": "A value from the end of the day makes a forecast during the day look far better than it can be.",
    "Date and time apart": "Sorted by the date alone, the rows of one day have no order.",
    "Possible leak": "A column recorded after the outcome makes a model look excellent and fail in use.",
    "Saved row numbers": "It can look predictive when the file is sorted.",
    "Duplicate rows": "Repeated rows count twice and can sit in both train and test.",
    "Copies hidden by an identifier": "The same event counts twice, and copies can sit in both train and test.",
    "Duplicate identifiers": "Joins on this key multiply rows, and one of the records may be outdated.",
    "Rows that belong together": "A random split puts almost the same row in train and test, so the test score looks too good.",
    "Unit errors": "One value 100 times too large outweighs years of normal ones, and creates two false returns.",
    "Publication delay": "A backtest would use values that nobody had yet.",
    "Invalid data type": "Text cannot be summed or compared, and dates as text sort alphabetically.",
    "Inconsistent date formats": "Text sorts and joins wrongly, and some dates may be read as another day.",
    "Mixed time zones": "The same clock time means different moments, so the order of rows can be wrong.",
    "Ambiguous dates": "A wrong guess moves values to another month without any error message.",
    "Impossible values": "At least one of the values is wrong, and what is computed from it is too.",
    "Outliers": "A few values can decide a mean, a correlation or a regression.",
    "Unexpected categories": "A typo becomes its own group with almost no rows.",
    "Inconsistent formatting": "The same thing is counted as two groups, and joins miss it.",
    "Constant columns": "It cannot explain any difference between rows.",
    "Almost constant columns": "A model may memorise the few exceptions.",
    "Duplicated columns": "It adds no information and makes regressions unstable.",
    "Potentially duplicated columns": "Together they carry the information of one and make regressions unstable.",
    "Chronological order": "Differences, lags and forward fills are wrong in unsorted data.",
    "Missing time intervals": "A return across a gap covers several periods.",
    "Unexpected weekend rows": "They may belong to another day.",
    "Missing dates by identifier": "Series of different length do not line up when compared, and an average over all of them changes when one enters or leaves.",
    "Many columns": "Problems in the other columns may have been missed.",
    "Check failed": "This kind of problem was not looked for.",
}

SEVERITY_ORDER = {ERROR: 0, REVIEW: 1, INFO: 2}
MAX_ROWS_KEPT = 2_000


@dataclass
class Issue:
    """One finding. ``rows`` holds up to 2,000 row positions for inspection."""

    check: str
    severity: str
    columns: list[str]
    count: int
    message: str
    treatment: str
    examples: str = ""
    rows: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    details: pd.DataFrame | None = None
    meta: dict = field(default_factory=dict)
    priority: str = ""  # fix, decide or just know; follows from the severity unless given
    title: str = ""  # shown instead of ``check``
    code: str = ""  # plain pandas to start from, written by fixes.attach

    def __post_init__(self) -> None:
        self.priority = self.priority or {ERROR: FIX, REVIEW: DECIDE}.get(self.severity, KNOW)

    @property
    def label(self) -> str:
        return self.title or self.check


def why(issue: Issue) -> str:
    return WHY.get(issue.title) or WHY.get(issue.check, "")


def _rank(issue: Issue) -> tuple[int, int, int]:
    leak = issue.check in ("Possible leak", "Possible look-ahead")  # the most expensive mistake comes first
    return PRIORITY_ORDER[issue.priority], int(not leak), SEVERITY_ORDER[issue.severity]


def _pos(mask: pd.Series | np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.asarray(mask, dtype=bool))[:MAX_ROWS_KEPT]


def _ex(values: object, n: int = 5) -> str:
    items = list(pd.unique(pd.Series(list(values)[:500], dtype=object)))[:n]  # type: ignore[call-overload]
    return ", ".join(f"{v:.6g}" if isinstance(v, (float, np.floating)) else repr(v) if isinstance(v, str) else str(v)
                     for v in items)


@dataclass
class Context:
    """Facts shared by the checks so they are computed once."""

    df: pd.DataFrame
    kinds: dict[str, str]
    times: list[str]
    entities: list[str]
    inferred: dict[str, str | None]
    dup: np.ndarray
    copies: set[str] = field(default_factory=set)  # columns identical to an earlier one
    units: dict[str, np.ndarray] = field(default_factory=dict)  # rows with a likely unit error, by column


# --------------------------------------------------------------------------- missing
def check_missing(ctx: Context) -> list[Issue]:
    df, n = ctx.df, len(ctx.df)
    counts = df.isna().sum()
    counts = counts[counts > 0].sort_values(ascending=False)
    issues = []
    empty = [c for c in counts.index if counts[c] == n]
    if empty:
        issues.append(Issue("Empty columns", ERROR, empty, n, f"{len(empty)} column(s) hold no values at all.",
                            "Remove them, unless the source should have filled them.", ", ".join(map(str, empty[:5]))))
    partial = counts[counts < n]
    if len(partial):
        mask = df[list(partial.index)].isna().any(axis=1)
        details = pd.DataFrame({"column": partial.index, "missing": partial.to_numpy(),
                                "missing %": (100 * partial.to_numpy() / n).round(2)})
        worst = 100 * partial.iloc[0] / n
        reasons = {c: r for c in partial.index[:5] if (r := explain_gap(df, c))}
        issues.append(Issue(
            "Missing values", REVIEW, list(partial.index), int(partial.sum()),
            f"{mask.sum():,} rows have at least one missing value; the worst column is {worst:.3g}% missing."
            + "".join(f" `{c}` is missing exactly when {r[0]}." for c, r in reasons.items()),
            "Find out why first: not recorded, not applicable, or lost? Then drop, fill forward within each "
            "identifier (time order only), or keep as missing. Never fill prices backwards: that leaks the future.",
            ", ".join(f"{c}: {v:,}" for c, v in partial.head(5).items()), _pos(mask), details,
            {"rows_affected": int(mask.sum()), "reasons": reasons}))
    blank_rows = df.isna().all(axis=1)
    if blank_rows.any():
        issues.append(Issue("Blank rows", ERROR, [], int(blank_rows.sum()), "Rows with no values in any column.",
                            "Remove them.", f"row {df.index[_pos(blank_rows)[0]]}", _pos(blank_rows)))
    return issues


def explain_gap(df: pd.DataFrame, col: str) -> tuple[str, str] | None:
    """(words, condition as code) when another column decides whether ``col`` is filled in."""
    gone = df[col].isna().to_numpy()
    if not 0.01 < gone.mean() < 0.99 or min(gone.sum(), (~gone).sum()) < 20:
        return None
    for other in df.columns[:60]:
        s = df[other]
        number = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if other == col or holds_lists(s) or not 2 <= safe_nunique(s) <= (500 if number else 50):
            continue
        rate = pd.Series(gone, index=s.to_numpy()).groupby(level=0).mean()
        always, never = rate.index[rate >= 0.999], rate.index[rate <= 0.001]
        if s.isna().mean() > 0.001 or len(always) + len(never) < len(rate) or not len(always) or not len(never):
            continue
        ref = f"df[{str(other)!r}]"
        if number and always.max() < never.min():
            return f"`{other}` is below {never.min():g}", f"{ref} < {never.min():g}"
        if number and always.min() > never.max():
            return f"`{other}` is above {never.max():g}", f"{ref} > {never.max():g}"
        if len(always) <= 3:
            values = always.tolist()
            return f"`{other}` is {' or '.join(map(repr, values))}", f"{ref}.isin({values!r})"
    return None


def check_placeholders(ctx: Context) -> list[Issue]:
    """Text tokens and sentinel numbers that stand for missing values."""
    issues = []
    for col, kind in ctx.kinds.items():
        s = ctx.df[col]
        if is_text(s):
            low = s.map({u: u.strip().lower() for u in s.dropna().unique() if isinstance(u, str)})
            mask = low.isin(NULL_TOKENS | SOFT_NULL_TOKENS)
            if mask.any() and not mask.all():
                hard = low[mask].isin(NULL_TOKENS).all() or ctx.inferred.get(col) in ("numeric", "datetime")
                issues.append(Issue(
                    "Placeholder for missing", ERROR if hard else REVIEW, [col], int(mask.sum()),
                    f"`{col}` uses text such as {_ex(s[mask], 3)} instead of a missing value." if hard else
                    f"`{col}` contains {_ex(s[mask], 3)}, which can mean missing or can be a real category.",
                    "Replace with a real missing value so counts and statistics are right." if hard else
                    "Keep it if it is an answer (no debt, no plan). Replace it only if it means unknown.",
                    _ex(s[mask]), _pos(mask), meta={"values": list(s[mask].unique())}))
        elif kind == NUMERIC and not numeric_date_kind(s, col):
            for value, mask in sentinel_values(s):
                issues.append(Issue(
                    "Placeholder for missing", ERROR if value < 0 or abs(value) >= 99_999 else REVIEW, [col], int(mask.sum()),
                    f"`{col}` is {value:.15g} in {int(mask.sum()):,} rows, far from the other values: a possible code for missing.",
                    f"Ask what it means. If it stands for unknown, d.replace({col!r}, {{{value:.15g}: None}}) before computing any statistic.",
                    f"{value:.15g}", _pos(mask), meta={"values": [value]}, title="Possible code for missing",
                    priority=FIX if value <= -99 or value >= 99_999 else DECIDE))
    return issues


def sentinel_values(s: pd.Series) -> list[tuple[float, pd.Series]]:
    """Repeated codes like -999 or 9999 that sit far outside the rest of the column."""
    out = []
    v = s.dropna()
    if v.empty or not np.isfinite(float(v.max())) or not np.isfinite(float(v.min())):
        v = v[np.isfinite(v.astype("float64"))] if len(v) else v
    if v.empty:
        return out
    # A code sits at the edge of the column: -1, or nines such as -999, 9999 or 99999999.
    edges = {float(v.min()), float(v.max())} | {-1.0, -99.0, -999.0, -9999.0, 999.0, 9999.0, 99999.0, 999999.0}
    codes = [e for e in sorted(edges) if e == -1 or re.fullmatch(r"-?9{2,}(\.0|\.9{1,4})?", f"{e:.4f}".rstrip("0").rstrip(".") or "0")
             or abs(e) in (2**31 - 1, 2**31, 1e20, 1e30)]
    for value in codes:
        mask = s == value
        hits = int(mask.fillna(False).sum())
        if hits < (2 if abs(value) > 1 else 3) or value == 99:
            continue
        rest = s[~mask.fillna(False)].dropna().astype("float64")
        if len(rest) < 5:
            continue
        if -1 > value and hits >= 3 and (rest < 0).mean() < 0.01:
            out.append((float(value), mask.fillna(False)))  # a repeated negative code in non-negative data
            continue
        lo, hi = rest.min(), rest.max()
        gap = max(hi - lo, abs(rest.median()), 1e-12)
        if value == -1:
            far = lo >= 0 and rest.median() > 5  # a lone -1 below strictly positive data
        else:
            far = value < lo - 0.5 * gap or value > hi + 0.5 * gap
        if far:
            out.append((float(value), mask.fillna(False)))
    return out + _edge_codes(s, v.astype("float64"), {c for c, _ in out})


def _edge_codes(s: pd.Series, v: pd.Series, known: set[float]) -> list[tuple[float, pd.Series]]:
    """Codes that are the exact minimum or maximum, repeat, and lie far from the bulk of the column.

    Unlike the test above this one also works next to a long honest tail, such as debt
    ratios of several hundred before a code of 999.
    """
    out = []
    for value in dict.fromkeys((float(v.min()), float(v.max()))):
        nines = abs(value) >= 999 and bool(re.fullmatch(r"-?9+", f"{value:.0f}")) and value == round(value)
        if value in known or not (nines or value in (-1.0, 0.0)):
            continue
        rest = v[v != value]
        hits = len(v) - len(rest)
        if hits < 3 or len(rest) < 5 or hits > 0.5 * len(v):
            continue
        lo, hi = float(rest.min()), float(rest.max())
        if nines:
            q1, q3 = rest.quantile(0.25), rest.quantile(0.75)
            beside = int((rest - value).abs().le(0.1 * abs(value)).sum())
            code = abs(value - rest.median()) > 10 * max(q3 - q1, 1e-12) and beside < hits
        elif value == -1:  # counts and scores that never go below zero otherwise
            code = lo >= 0 and hi >= 5 and rest.nunique() >= 5 and bool((rest == rest.round()).all())
        else:  # a score of zero where the lowest real score is far above
            code = hits <= 0.02 * len(v) and lo > 0.5 * (hi - lo) and not _is_price(s.name)
        if code:
            out.append((value, (s == value).fillna(False)))
    return out + _survey_codes(s, v, known | {c for c, _ in out})


def _survey_codes(s: pd.Series, v: pd.Series, known: set[float]) -> list[tuple[float, pd.Series]]:
    """96 to 99 (or 996 to 999) above a clear gap: refused, unknown, not applicable. Several can stand side by side."""
    if name_tokens(s.name) & {"percent", "pct", "score", "share", "percentile", "rate", "price"} or len(v) < 50 or not (v == v.round()).all():
        return []
    counts = v.value_counts().sort_index()
    codes = [c for c in counts.index[-4:] if re.fullmatch(r"9+[6-9]", f"{c:.0f}")]
    rest = counts[~counts.index.isin(codes)]
    if not codes or len(rest) < 5 or counts[codes].sum() < 5 or counts[codes].min() < 3 or rest.index[-1] > 0.8 * min(codes) or rest.index[0] < 0:
        return []
    return [(float(c), (s == c).fillna(False)) for c in codes if c not in known]


# --------------------------------------------------------------------------- duplicates
def duplicates_are_justified(df: pd.DataFrame, times: list[str] | None = None) -> tuple[bool, str]:
    """Can exact duplicate rows be removed without a human decision?

    Yes when a record identifier is repeated too, or when the data has one row per
    identifier and day. No for tick-like data, where identical trades can both be real.
    """
    dup = duplicate_mask(df)
    if not dup.any():
        return False, "There are no duplicate rows."
    base = df.loc[~dup]
    for col in df.columns:
        if is_id_name(col) and base[col].notna().all() and safe_nunique(base[col]) == len(base):
            return True, f"`{col}` is unique once the copies are removed, so they are the same record."
    times = find_time_columns(df) if times is None else times
    entities = find_entity_columns(df)
    for entity, period in temporal.find_panels(base, times, entities, limit=1):
        sizes = temporal.panel_sizes(base, entity, period)
        if len(sizes) >= 20 and sizes.nunique() == 1 and sizes.iloc[0] > 1:
            return True, f"Without the copies every `{entity}` has exactly {sizes.iloc[0]:,} rows on each `{period}`, so they are the same record."
    if times:
        ts = as_datetime(base[times[0]])
        daily = bool((ts.dropna() == ts.dropna().dt.normalize()).all())
        subset = pd.DataFrame({"t": ts, **{e: base[e] for e in entities[:1]}})
        if daily and entities and not subset.duplicated().mean() > 0.01:
            return True, f"There is otherwise one row per `{entities[0]}` and `{times[0]}`."
        if not daily:
            return False, "Timestamps are intraday and there is no record id: identical rows may be separate events."
    return False, "No identifier shows that the copies are the same record."


def _first_pair(df: pd.DataFrame, dup: np.ndarray) -> list:
    """Row labels of the first duplicate and the row it repeats."""
    at = int(np.flatnonzero(dup)[0])
    row = df.iloc[[at]].astype(str)
    earlier = df.iloc[:at]
    same = np.ones(at, dtype=bool)
    for col in df.columns:
        same &= (earlier[col].astype(str) == row[col].iloc[0]).to_numpy(dtype=bool, na_value=True)
        if same.sum() <= 1:
            break
    return [df.index[int(np.flatnonzero(same)[0])], df.index[at]] if same.any() else [df.index[at]]


def check_duplicate_rows(ctx: Context) -> list[Issue]:
    if not ctx.dup.any():
        return []
    ok, why = duplicates_are_justified(ctx.df, ctx.times)
    every = duplicate_mask(ctx.df, keep=False)
    return [Issue("Duplicate rows", ERROR if ok else REVIEW, list(ctx.df.columns), int(ctx.dup.sum()),
                  f"{int(ctx.dup.sum()):,} rows repeat an earlier row in every column. {why}",
                  "Keep the first copy." if ok else "Ask whether repeats can be real before removing them.",
                  f"rows {', '.join(map(str, _first_pair(ctx.df, ctx.dup)))} are identical", _pos(every), meta={"justified": ok})]


def check_hidden_copies(ctx: Context) -> list[Issue]:
    found = structure.hidden_copies(ctx.df, ctx.times)
    if found is None:
        return []
    names = ", ".join(f"`{c}`" for c in found.ignored)
    by_chance = found.count <= 2 * found.expected
    shown = ctx.df.iloc[found.rows[:2]][found.ignored[0]].tolist()
    return [Issue(
        "Copies hidden by an identifier", INFO if by_chance else REVIEW, found.ignored, found.count,
        f"{int(ctx.dup.sum()):,} rows repeat an earlier row in every column, but {found.count:,} rows do once {names} is ignored."
        + (f" The other columns have so few combinations that about {found.expected:,} repeats are expected by chance." if by_chance else ""),
        "Nothing to do unless you know they are copies." if by_chance else
        "Compare the pairs. If they are the same event loaded twice, keep one: d.drop_duplicates([the other columns]). Never automatic.",
        f"{found.ignored[0]} {shown[0]} and {shown[1]}", found.rows[:MAX_ROWS_KEPT], meta={"ignored": found.ignored})]


def check_row_groups(ctx: Context) -> list[Issue]:
    g = structure.row_groups(ctx.df, ctx.times)
    if g is None:
        return []

    def listed(cols: list[str]) -> str:
        return ", ".join(f"`{c}`" for c in cols[:5]) + (f" and {len(cols) - 5} more" if len(cols) > 5 else "")

    partner = f" The rows of a group differ by `{g.partner}`." if g.partner else ""
    alone = f" {g.single:,} have only one row" + (f" ({', '.join(f'{k}: {v}' for k, v in list(g.alone.items())[:5])})" if g.alone else "") + "." \
        if g.single else ""
    repeated = ctx.df[g.key][ctx.df[g.key].duplicated(keep=False)]
    example = ctx.df[g.key] == repeated.iloc[0]
    details = pd.DataFrame({"column": [*g.shared, *g.changing], "within the group": ["identical"] * len(g.shared) + ["changes"] * len(g.changing)})
    return [Issue(
        "Rows that belong together", REVIEW, [g.key], len(repeated),
        f"{g.groups:,} `{g.key}` values cover {int(ctx.df[g.key].notna().sum()):,} rows.{alone}{partner} Identical within it: "
        f"{listed(g.shared)}. Changing: {listed(g.changing)}." + (" Measured on a sample of the groups." if g.sampled else ""),
        f"Keep each `{g.key}` on one side of train/test, for example with GroupKFold.",
        f"{g.key} {repeated.iloc[0]} has {int(example.sum())} rows", _pos(example), details,
        {"key": [g.key], "shared": g.shared, "changing": g.changing, "partner": g.partner})]


def check_unit_errors(ctx: Context) -> list[Issue]:
    """Decimal and unit slips. Needs a time column: without order there are no neighbours."""
    issues: list[Issue] = []
    if not ctx.times:
        return issues
    time = ctx.times[0]
    entity = next((e for e in ctx.entities if value_counts(ctx.df[e]).median() >= 5), None)
    for col, kind in ctx.kinds.items():
        s = ctx.df[col]
        if kind != NUMERIC or col in ctx.copies or col in ctx.times or is_identifier(s, col) or is_row_number(s) or safe_nunique(s) < 10:
            continue
        for _, mask in sentinel_values(s):
            s = s.mask(mask)
        found = structure.unit_errors(ctx.df.assign(**{col: s}) if s is not ctx.df[col] else ctx.df, col, time, entity)
        if found.empty:
            continue
        ctx.units[col] = found["position"].to_numpy()
        factors = ", ".join(f"×{f:g}" if f >= 1 else f"÷{1 / f:g}" for f in sorted(found["likely factor"].unique()))
        sure = bool(((found["likely factor"] >= 100) | (found["likely factor"] <= 0.01)).all())
        first = found.iloc[0]
        issues.append(Issue(
            "Unit errors", ERROR if sure else REVIEW, [col], len(found),
            f"{len(found):,} value(s) of `{col}` are off by about {factors} for a single row and then return to normal"
            f"{f' within the same `{entity}`' if entity else ''}.",
            f"Look at the values before and after with d.rows(). If you agree, d.fix_units({col!r}) divides them by the factor.",
            f"{first['before']:.6g} → {first['value']:.6g} → {first['after']:.6g}", ctx.units[col][:MAX_ROWS_KEPT],
            found.drop(columns="position"), {"factors": dict(zip(found["row"], found["likely factor"]))}))
    return issues


def check_publication(ctx: Context) -> list[Issue]:
    p = structure.publication(ctx.df, ctx.times, ctx.entities)
    if p is None:
        return []
    early = f" {p.before:,} rows were published before their own date." if p.before else ""
    row = ctx.df.iloc[p.delayed[0]]
    return [Issue(
        "Publication delay", REVIEW, [p.event, p.published], len(p.delayed),
        f"`{p.published}` is typically {temporal.humanize(p.median)} after `{p.event}`, at most {temporal.humanize(p.maximum)}.{early} "
        f"Joining on `{p.event}` would use the future: the value was not known yet.",
        f"Join on `{p.published}` with pd.merge_asof. d.rows() on this finding prints the code.",
        f"{p.event} {row[p.event]}, {p.published} {row[p.published]}", p.delayed, meta={"code": p.code()})]


def check_duplicate_ids(ctx: Context) -> list[Issue]:
    issues, base = [], ctx.df.loc[~ctx.dup]
    n = len(base)
    for col in base.columns:
        s = base[col]
        if not name_tokens(col) & (ID_TOKENS | ENTITY_TOKENS) or pd.api.types.is_float_dtype(s) or col in ctx.times or n < 5 or holds_lists(s):
            continue
        others = any(c != col and is_id_name(c) for c in base.columns)  # then this may be a reference to something else
        unique = safe_nunique(s)
        if 0.8 * s.notna().sum() <= unique < s.notna().sum():
            mask = ctx.df[col].notna() & duplicate_mask(ctx.df, [col], keep=False) & ~ctx.dup
            mask &= ctx.df[col].isin(s[s.duplicated()])
            issues.append(Issue(
                "Duplicate identifiers", REVIEW if others else ERROR, [col], int(s.dropna().duplicated().sum()),
                f"`{col}` is nearly unique, but some values are shared by rows with different content.",
                "Compare the conflicting rows: they may be corrections, so the last one could be the right one.",
                _ex(s[s.duplicated()].dropna()), _pos(mask), meta={"key": [col]}))
    if ctx.entities and ctx.times:
        entity, time = ctx.entities[0], ctx.times[0]
        ts = as_datetime(base[time])
        pair = pd.DataFrame({"e": base[entity], "t": ts})
        repeated = pair.duplicated(keep=False) & pair["t"].notna() & pair["e"].notna()
        share = repeated.mean()
        if 0 < share < 0.2:
            daily = bool((ts.dropna() == ts.dropna().dt.normalize()).all())
            positions = np.flatnonzero(~ctx.dup)[repeated.to_numpy()]
            if all(temporal.clock_change(t, "autumn") for t in pair["t"][repeated].unique()):
                return [*issues, Issue(
                    "Duplicate identifiers", INFO, [entity, time], int(pair[repeated].duplicated().sum()),
                    f"Some (`{entity}`, `{time}`) pairs appear twice, all when the clocks go back in autumn. That hour happens twice, so both rows are real.",
                    "Keep both. Use UTC to tell them apart, and expect a join on this key to multiply these rows.",
                    _ex(pair["t"][repeated].astype(str)), positions[:MAX_ROWS_KEPT], meta={"key": [entity, time]}, title="Clock change")]
            issues.append(Issue(
                "Duplicate identifiers", ERROR if daily else REVIEW, [entity, time],
                int(pair[repeated].duplicated().sum()),
                f"Some (`{entity}`, `{time}`) pairs appear more than once with different values.",
                "Decide which record is right: often the latest is a correction. Joins on this key would multiply rows.",
                _ex(base.loc[repeated, entity]), positions[:MAX_ROWS_KEPT], meta={"key": [entity, time]}))
    return issues


# --------------------------------------------------------------------------- types and formats
def check_types(ctx: Context) -> list[Issue]:
    issues = []
    for col in ctx.df.columns:
        s, inferred = ctx.df[col], ctx.inferred.get(col)
        if ctx.kinds[col] == NUMERIC:
            kind = numeric_date_kind(s, col)
            if kind:
                label = "YYYYMMDD numbers" if kind == "YYYYMMDD" else "Excel day numbers" if kind == "excel" else f"epoch timestamps ({kind})"
                code = plain.dates(s)
                issues.append(Issue("Invalid data type", REVIEW, [col], int(s.notna().sum()),
                                    f"`{col}` stores dates as {label}.", f"Convert to a datetime: {code}",
                                    _ex(s.dropna().head(3)), meta={"to": "datetime", "code": code}))
            continue
        if not is_text(s):
            continue
        if inferred == "numeric":
            p = parse_numeric(s)
            if p.leading_zeros and is_id_name(col):
                continue
            if p.n_failed:
                values = s.astype(object)
                bad = p.values.isna() & s.notna() & ~values.map(
                    lambda v: isinstance(v, str) and v.strip().lower() in NULL_TOKENS | SOFT_NULL_TOKENS)
                issues.append(Issue(
                    "Invalid data type", ERROR, [col], p.n_failed,
                    f"`{col}` is numeric except for {p.n_failed:,} value(s) that are not numbers.",
                    "Look at the exceptions, then convert; anything unreadable becomes missing.",
                    ", ".join(map(repr, p.failed)), _pos(bad), meta={"to": "numeric"}))
            else:
                extra = " Some values have a % sign and others do not." if p.percent == "mixed" else ""
                issues.append(Issue(
                    "Invalid data type", REVIEW if p.leading_zeros or extra else INFO, [col], p.n_ok,
                    f"`{col}` holds numbers stored as text.{extra}"
                    + (" Leading zeros suggest a code, not a quantity." if p.leading_zeros else ""),
                    "Keep as text if it is a code." if p.leading_zeros else
                    "Leave it, unless you join with a table that stores it as a number." if is_id_name(col) and not extra else "Convert to a number.",
                    _ex(s.dropna().head(200), 4), meta={"to": "numeric"},
                    priority="" if p.leading_zeros or extra else KNOW if is_id_name(col) else FIX))
        elif inferred == "boolean":
            issues.append(Issue("Invalid data type", INFO, [col], int(s.notna().sum()),
                                f"`{col}` is a true/false flag stored as text.", "Convert to boolean.",
                                _ex(s.dropna()), meta={"to": "boolean"}))
        elif s.dtype == object:
            types = s.dropna().map(type).map(lambda t: t.__name__).value_counts()
            if len(types) > 1 and set(types.index) != {"int", "float"}:
                rare = s.map(lambda v: type(v).__name__) == types.index[-1]
                issues.append(Issue("Invalid data type", ERROR, [col], int(types.iloc[1:].sum()),
                                    f"`{col}` mixes Python types: "
                                    + ", ".join(f"{k} ({v:,})" for k, v in types.items()) + ".",
                                    "Convert to one type.", _ex(s[rare]), _pos(rare), meta={"to": "text"}))
    return issues


def check_dates(ctx: Context) -> list[Issue]:
    issues = []
    for col, inferred in ctx.inferred.items():
        if inferred != "datetime":
            continue
        s = ctx.df[col]
        p = parse_datetime(s)
        listing = ", ".join(f"{k}: {v:,}" for k, v in p.formats.items())
        if p.conflict or p.ambiguous:
            why = ("some rows can only be day-first and others only month-first" if p.conflict
                   else "no value settles whether day or month comes first")
            first = next(e for e in p.examples if re.match(r"\d{1,2}[/-]\d{1,2}[/-]", e))
            choices = [(name, order, parse_datetime(pd.Series([first]), dayfirst=order).values.iloc[0])
                       for name, order in (("day first", True), ("month first", False))]
            code = "\n".join(f"# {name}: {first} becomes {'an error' if pd.isna(day) else day.date()}\n# " +
                             plain.to_datetime_call(s, order).replace("\n", "\n# ") for name, order, day in choices)
            issues.append(Issue(
                "Ambiguous dates", ERROR if p.conflict else REVIEW, [col], sum(p.formats.get(k, 0) for k in
                                                                               ("a/b/YYYY", "a-b-YYYY")),
                f"`{col}` has dates such as 03/04/2024 and {why}.",
                "Confirm the convention with the data owner, then run one of the two pd.to_datetime calls that d.rows() prints for this finding.",
                _ex(s.dropna()), meta={"to": "datetime", "ask_order": True, "code": code}, priority=DECIDE))
        if len(p.formats) > 1:
            issues.append(Issue(
                "Inconsistent date formats", ERROR, [col], int(sum(p.formats.values()) - max(p.formats.values())),
                f"`{col}` mixes {len(p.formats)} date formats ({listing}).",
                "Convert to a datetime, which removes the difference: d.clean() does it when every format is certain. "
                "d.rows() on this finding prints the pd.to_datetime code.", _ex(p.examples),
                meta={"to": "datetime"} | ({} if p.conflict or p.ambiguous else {"code": plain.dates(s)})))
        elif not (p.conflict or p.ambiguous):
            code = plain.to_datetime_call(s)
            run = f"Run {code}. d.clean() does the same." if "\n" not in code else \
                "d.clean() converts it, and d.rows() on this finding prints the pd.to_datetime code."
            issues.append(Issue("Invalid data type", INFO, [col], p.n_ok, f"`{col}` holds dates stored as text, as in every CSV file.",
                                run, _ex(s.dropna().head(3)), meta={"to": "datetime", "code": code}, title="Dates stored as text", priority=FIX))
        offsets = s.dropna().astype(str).str.extract(r":\d{2}(?:\.\d+)?\s*(Z|UTC|[+-]\d{2}:?\d{2})$")[0].dropna()
        if offsets.nunique() > 1:
            changes = int((offsets != offsets.shift()).sum()) - 1
            season = changes <= max(2, len(offsets) // 1_000)
            shown = {o: s[offsets.index[offsets == o][0]] for o in offsets.unique()[:3]} if s.index.is_unique else dict.fromkeys(offsets.unique()[:3], "")
            issues.append(Issue(
                "Mixed time zones", INFO if season else REVIEW, [col], len(offsets),
                f"`{col}` mixes {offsets.nunique()} UTC offsets" + (", as local time does when the clocks change." if season else " from row to row."),
                "Convert to one zone before comparing or sorting: d.clean() and d.convert() use UTC.",
                "; ".join(f"{o}: {v}" for o, v in shown.items())))
        if p.n_failed:
            bad = p.values.isna() & s.notna() & ~s.isin([t for t in s.dropna().unique() if isinstance(t, str) and
                                                        t.strip().lower() in NULL_TOKENS | SOFT_NULL_TOKENS])
            issues.append(Issue("Invalid data type", ERROR, [col], p.n_failed,
                                f"`{col}` has {p.n_failed:,} value(s) that are not valid dates.",
                                "Correct them by hand, or convert and let them become missing.",
                                ", ".join(map(repr, p.failed)), _pos(bad), meta={"to": "datetime"}))
    return issues


# --------------------------------------------------------------------------- impossible values
_NON_NEGATIVE = {"volume", "vol", "qty", "quantity", "size", "shares", "count", "age", "height", "weight",
                 "distance", "duration", "trades", "spread", "volatility", "variance", "std", "n"}
_PRICE = {"price", "px", "open", "high", "low", "close", "bid", "ask", "mid", "vwap", "strike", "settle", "last"}
_SIGNED = {"change", "chg", "diff", "delta", "return", "returns", "ret", "pnl", "net", "imbalance", "zscore", "log"}


_STRONG_PRICE = {"price", "px", "bid", "ask", "vwap"}
_PRICE_WORDS = {"adj", "adjusted", "unadjusted", "day", "daily", "prev", "previous", "usd", "eur", "gbp", "chf", "jpy"}


_QUANTITY = {"size", "sz", "qty", "quantity", "vol", "volume", "count", "ct", "orders", "n", "depth", "iv", "notional", "amount", "value", "dom",
             "lots", "shares", "trades", "distance", "imbalance"}
_POWER = {"mwh", "kwh", "mw", "lbmp", "lmp", "electricity", "epex"}


def _is_price(name: object) -> bool:
    """'open', 'high' or 'last' mean a price on their own, but not in open_accounts, last_payment_amount or bid_volume."""
    tokens = name_tokens(name)
    if tokens & _QUANTITY:
        return False
    others = {t for t in tokens - _PRICE - _PRICE_WORDS if not t.isdigit()}
    return bool(tokens & _STRONG_PRICE) or bool(tokens & _PRICE) and not others


def _find(ctx: Context, *names: str) -> str | None:
    for col, kind in ctx.kinds.items():
        if kind == NUMERIC and str(col).strip().lower() in names:
            return col
    return None


def bid_ask_pairs(ctx: Context) -> list[tuple[str, str]]:
    """Matching bid and ask price columns, such as Bid/Ask or bid_px_2/ask_px_2. Sizes are left out."""
    numeric = {str(c).lower(): c for c, k in ctx.kinds.items() if k == NUMERIC}
    out = []
    for low, col in numeric.items():
        tokens = name_tokens(col)
        if tokens & _QUANTITY:
            continue
        if "bid" in low and (other := numeric.get(low.replace("bid", "ask", 1))) is not None:
            a, b = ctx.df[col].astype("float64"), ctx.df[other].astype("float64")
            if ((a - b).abs() / ((a.abs() + b.abs()) / 2).replace(0, np.nan)).median() < 0.2:  # two prices of one thing are close
                out.append((col, other))
    return out


def check_impossible(ctx: Context) -> list[Issue]:
    df, issues = ctx.df, []

    def add(cols: list[str], mask: pd.Series, message: str, where: str, severity: str = ERROR,
            fix: str = "Check the source; if it cannot be corrected, set to missing.", check: str = "Impossible values",
            **meta: object) -> None:
        mask = mask.fillna(False).astype(bool)
        if mask.any():
            shown = df.loc[mask.to_numpy(), cols].head(3)
            text = "; ".join(", ".join(f"{c}={v}" for c, v in r.items()) for r in shown.to_dict("records"))
            issues.append(Issue(check, severity, cols, int(mask.sum()), message, fix, text, _pos(mask), meta={"where": where, **meta}))

    power = any(name_tokens(c) & _POWER for c in df.columns)
    doubt = INFO if power else REVIEW  # power prices are often zero or negative
    for col, kind in ctx.kinds.items():
        if kind != NUMERIC or col in ctx.copies or numeric_date_kind(df[col], col):
            continue
        s, tokens, ref = df[col], name_tokens(col), f"df[{col!r}]"
        if pd.api.types.is_float_dtype(s):
            add([col], pd.Series(np.isinf(s.to_numpy(dtype="float64", na_value=np.nan)), index=s.index),
                f"`{col}` contains infinite values, usually from a division by zero.", f"np.isinf({ref})", rule="infinite")
        if tokens & _SIGNED:
            continue
        sentinels = [v for v, _ in sentinel_values(s)]
        body = s.where(~s.isin(sentinels)) if sentinels else s
        real = f" & ~{ref}.isin({[float(v) for v in sentinels]})" if sentinels else ""  # codes for missing are another finding
        negative = body < 0
        if tokens & _NON_NEGATIVE:
            if negative.mean() < 0.2:
                add([col], negative, f"`{col}` should not be negative.", f"({ref} < 0){real}", rule="negative")
        elif _is_price(col) and ((body < 0).mean() < 0.2 or len(df) < 5):
            add([col], negative, f"`{col}` is negative. Real for spreads, power and rare futures prints "
                                 "(oil in April 2020), wrong for shares.", f"({ref} < 0){real}", doubt, rule="negative")
        if _is_price(col) and 0 < (body == 0).mean() < 0.2:
            add([col], body == 0, f"`{col}` is zero, which often means no quote rather than a real price.", f"{ref} == 0", doubt,
                rule="zero")
        if "age" in tokens and not tokens & {"account", "loan", "months", "days", "vehicle", "building"}:
            young, rest = body < 10, body[body >= 10]
            if 0 < young.mean() < 0.02 and rest.min() >= 15:
                add([col], young, f"`{col}` is below 10 in a few rows, although everyone else is {rest.min():.0f} or older.", f"({ref} < 10){real}", REVIEW,
                    rule="low")
        if "age" in tokens:
            add([col], body > 120, f"`{col}` is above 120.", f"({ref} > 120){real}", rule="high")
        if tokens & {"probability", "prob", "weight", "fraction"} and body.max() > 1 and (body > 1).mean() < 0.05:
            add([col], body > 1, f"`{col}` is above 1 although nearly every value lies between 0 and 1.", f"({ref} > 1){real}", REVIEW,
                rule="high")
        if tokens & {"lat", "latitude"}:
            add([col], body.abs() > 90, f"`{col}` is outside -90 to 90.", f"({ref}.abs() > 90){real}", rule="range")
        if tokens & {"lon", "lng", "longitude"}:
            add([col], body.abs() > 180, f"`{col}` is outside -180 to 180.", f"({ref}.abs() > 180){real}", rule="range")

    high, low = _find(ctx, "high"), _find(ctx, "low")
    pairs = bid_ask_pairs(ctx)
    if high and low:
        crossed = df[high] < df[low]
        add([high, low], crossed, f"`{high}` is below `{low}`.", f"df[{high!r}] < df[{low!r}]")
        for name in ("open", "close"):
            col = _find(ctx, name)
            if col:
                slack = 1e-9 * df[high].abs()
                outside = (df[col] > df[high] + slack) | (df[col] < df[low] - slack)
                add([col, high, low], outside & ~crossed.fillna(False),
                    f"`{col}` lies outside the low-high range. An adjusted close next to unadjusted highs and lows "
                    "also does this.", f"(df[{col!r}] > df[{high!r}]) | (df[{col!r}] < df[{low!r}])", ERROR if outside.mean() < 0.05 else REVIEW)
    for bid, ask in pairs:
        crossed = df[bid] > df[ask]
        often = crossed.mean() > 0.2
        add([bid, ask], crossed, f"`{bid}` is above `{ask}` (crossed market)" + (
            f" in {100 * crossed.mean():.0f}% of rows. That is too often to be real: the columns may be swapped or the book rebuilt wrongly."
            if often else ". Possible for an instant across venues, wrong on one venue."),
            f"df[{bid!r}] > df[{ask!r}]", ERROR if often else REVIEW, "Find the cause before using the spread or mid price." if often else
            "Drop if it lasts or comes from a single venue.", swapped=often)

    now = pd.Timestamp.now()
    dates = {}
    for col in ctx.times:
        ts = as_datetime(df[col])
        dates[col] = ts
        ref = f"pd.to_datetime(df[{col!r}], errors='coerce')"
        old = ts < pd.Timestamp("1900-01-02")
        epoch = ts.dt.normalize() == pd.Timestamp("1970-01-01")
        add([col], old, f"`{col}` has dates before 1900.", f"{ref} < '1900-01-02'", rule="date")
        near = (ts - pd.Timestamp("1970-01-01")).abs().between(pd.Timedelta(days=1), pd.Timedelta(days=400)).any()
        if epoch.mean() < 0.05 and not near:  # a series that runs through 1970 is fine
            add([col], epoch, f"`{col}` falls on 1970-01-01, the value a zero timestamp turns into.", f"{ref}.dt.normalize() == '1970-01-01'", rule="date")
        if not name_tokens(col) & {"expiry", "expiration", "maturity", "due", "end", "settlement", "forecast"}:
            add([col], ts > now + pd.Timedelta(days=1), f"`{col}` lies in the future.", f"{ref} > pd.Timestamp.now()", REVIEW, rule="date")
    for start_name, end_name in (("start", "end"), ("trade", "settlement"), ("open", "close"), ("entry", "exit")):
        a = next((c for c in dates if start_name in name_tokens(c)), None)
        b = next((c for c in dates if end_name in name_tokens(c)), None)
        if a and b and a != b:
            add([a, b], dates[b] < dates[a], f"`{b}` is earlier than `{a}`.",
                f"pd.to_datetime(df[{b!r}], errors='coerce') < pd.to_datetime(df[{a!r}], errors='coerce')")
    return issues


# --------------------------------------------------------------------------- outliers
def group_labels(df: pd.DataFrame, entities: list[str]) -> str | None:
    """Identifier to compare within, when there are enough rows per identifier."""
    for col in entities:
        sizes = value_counts(df[col])
        if len(sizes) >= 2 and sizes.median() >= 20:
            return col
    return None


def outlier_bounds(s: pd.Series, groups: pd.Series | None = None, k: float = 3.0) -> tuple[pd.Series, pd.Series]:
    """Tukey fences ``k`` interquartile ranges beyond the quartiles, optionally per group."""
    v = s.astype("float64").replace([np.inf, -np.inf], np.nan)
    if groups is None:
        q1, q3 = v.quantile(0.25), v.quantile(0.75)
        return (pd.Series(q1 - k * (q3 - q1), index=s.index), pd.Series(q3 + k * (q3 - q1), index=s.index))
    frame = pd.DataFrame({"v": v.to_numpy(), "g": groups.to_numpy()})
    q = frame.groupby("g", observed=True)["v"].quantile([0.25, 0.75]).unstack()
    spread = q[0.75] - q[0.25]
    lo = frame["g"].map(q[0.25] - k * spread).astype("float64").to_numpy()
    hi = frame["g"].map(q[0.75] + k * spread).astype("float64").to_numpy()
    return pd.Series(lo, index=s.index), pd.Series(hi, index=s.index)


def check_outliers(ctx: Context) -> list[Issue]:
    issues = []
    entity = group_labels(ctx.df, ctx.entities)
    groups = ctx.df[entity] if entity else None
    for col, kind in ctx.kinds.items():
        s = ctx.df[col]
        if (kind != NUMERIC or col in ctx.copies or is_identifier(s, col) or is_row_number(s)
                or numeric_date_kind(s, col) or safe_nunique(s) < 10):
            continue
        for value, mask in sentinel_values(s):
            s = s.mask(mask)
        v = s.astype("float64").replace([np.inf, -np.inf], np.nan)
        if col in ctx.units:
            v.iloc[ctx.units[col]] = np.nan  # already reported as unit errors
        lo, hi = outlier_bounds(v, groups)
        spread_ok = hi > lo  # zero spread would flag every deviation
        mask = ((v < lo) | (v > hi)) & spread_ok
        count = int(mask.sum())
        if not count:
            continue
        reach = (v - (lo + hi) / 2).abs()[mask] / ((hi - lo) / 2)[mask]
        if count <= 1e-5 * len(v) and reach.max() < 1.5:
            continue  # a million normal draws contain a few of these
        where = f" within its `{entity}`" if entity else ""
        share = 100 * count / max(int(v.notna().sum()), 1)
        extremes = v[mask].reindex((v - (lo + hi) / 2)[mask].abs().sort_values(ascending=False).index[:5])
        median = groups.map(v.groupby(groups, observed=True).median()).astype("float64") if groups is not None \
            else pd.Series(v.median(), index=v.index)
        positive = v.dropna().gt(0).all()
        remaining = count
        if positive:
            log_lo, log_hi = outlier_bounds(np.log(v), groups)
            remaining = int((((np.log(v) < log_lo) | (np.log(v) > log_hi)) & spread_ok).sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (v / median).abs()
        scale = mask & (median != 0) & ((ratio > 20) | (ratio < 0.05)) & positive
        if 0 < scale.sum() <= max(1, min(5, 0.01 * len(v)), 0.0005 * len(v)) and remaining:
            severity, message = REVIEW, (f"{count:,} extreme values in `{col}`{where}; {int(scale.sum()):,} differ from the "
                                         "median by a factor of 20 or more, which suggests a unit or decimal error.")
            fix = "Compare with neighbouring rows. If the level jumps back at once, treat it as an error."
        elif share > 1 or remaining <= 0.1 * count:
            if share > 1:
                message = (f"`{col}` is heavy-tailed or skewed: {share:.2g}% of values lie far from the middle{where}. "
                           "That is a property of the data, not a set of errors.")
            else:
                message = f"{count:,} values far from the middle of `{col}`{where} that are ordinary on a log scale: the column is skewed."
            severity = INFO
            fix = "Keep them. Use medians or a log scale to look at the column."
        else:
            severity, message = REVIEW, f"{count:,} extreme values in `{col}`{where} ({share:.2g}%)."
            fix = "Inspect before touching: large moves can be real. Flag them rather than delete."
        issues.append(Issue("Outliers", severity, [col], count, message, fix, _ex(extremes),
                            _pos(mask.fillna(False)), meta={"entity": entity}))
    return issues


# --------------------------------------------------------------------------- columns and categories
def check_saved_index(ctx: Context) -> list[Issue]:
    """Row numbers that were written to the file."""
    issues, n = [], len(ctx.df)
    numbers = [c for c in ctx.df.columns if is_saved_index(ctx.df[c], c)]
    if numbers:
        issues.append(Issue("Saved row numbers", INFO, numbers, n, "The column only counts the rows, probably a saved index.",
                            "Remove it.", ", ".join(map(str, numbers[:3]))))
    return issues


def check_constant(ctx: Context) -> list[Issue]:
    issues, n = [], len(ctx.df)
    constant, near = [], []
    for col in ctx.df.columns:
        s = ctx.df[col]
        if s.isna().all() or n < 2:
            continue
        if n > 20_000:  # a varied sample rules the column out without counting every value
            sample = value_counts(s.sample(5_000, random_state=0))
            if len(sample) and sample.iloc[0] < 0.95 * sample.sum():
                continue
        counts = value_counts(s)
        if len(counts) == 1:
            constant.append((col, counts.index[0]))
        elif n >= 200 and counts.iloc[0] / n > 0.995:
            near.append((col, counts.index[0]))
    if constant:
        issues.append(Issue("Constant columns", INFO, [c for c, _ in constant], n,
                            "The same value in every filled row, so the column cannot explain any difference.",
                            "Drop, but note the value: it may be metadata such as the currency.",
                            ", ".join(f"{c} = {v}" for c, v in constant[:5])))
    if near:
        issues.append(Issue("Almost constant columns", INFO, [c for c, _ in near], n,
                            "One value fills more than 99.5% of rows.", "Look at the exceptions: they may be the point.",
                            ", ".join(f"{c} = {v}" for c, v in near[:5])))
    return issues


def _canonical(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def case_variants(s: pd.Series) -> dict[str, str]:
    """Map spellings that differ only by case to the most frequent spelling."""
    counts = value_counts(s.dropna())
    counts = counts[[isinstance(i, str) for i in counts.index]]
    mapping: dict[str, str] = {}
    forms: dict[str, list[tuple[int, str]]] = {}
    for value, count in counts.items():
        forms.setdefault(_canonical(value).casefold(), []).append((int(count), value))
    for group in forms.values():
        totals: dict[str, int] = {}
        for count, value in group:
            totals[_canonical(value)] = totals.get(_canonical(value), 0) + count
        if len(totals) > 1:
            best = max(totals, key=lambda k: totals[k])
            mapping.update({_canonical(v): best for _, v in group if _canonical(v) != best})
    return mapping


def typo_candidates(s: pd.Series) -> dict[str, str]:
    """Rare categories spelled almost like a common one: {'Techology': 'Technology'}."""
    counts = value_counts(s.dropna())
    counts = counts[[isinstance(i, str) for i in counts.index]]
    total = counts.sum()
    if len(counts) > 200 or total < 30:
        return {}
    skip = {k.casefold() for k in case_variants(s)}
    rare = [v for v, c in counts.items() if c <= max(2, 0.01 * total) and len(v.strip()) >= 5]
    common = [v for v, c in counts.items() if c > max(2, 0.01 * total)]
    out = {}
    for value in rare:
        if _canonical(value).casefold() in skip or re.search(r"\d", value):
            continue
        match = difflib.get_close_matches(value, common, n=1, cutoff=0.82)
        if match and counts[match[0]] >= 10 * counts[value] and _canonical(value).casefold() != match[0].casefold():
            out[value] = match[0]
    return out


def check_categories(ctx: Context) -> list[Issue]:
    issues = []
    for col, kind in ctx.kinds.items():
        s = ctx.df[col]
        if kind != CATEGORICAL or not is_text(s) or ctx.inferred.get(col):
            continue
        typos = typo_candidates(s)
        if typos:
            mask = s.isin(list(typos))
            issues.append(Issue("Unexpected categories", REVIEW, [col], int(mask.sum()),
                                f"`{col}` has rare values spelled almost like common ones.",
                                "Merge if it is a typo; keep if it is a separate category.",
                                ", ".join(f"{k!r} → {v!r}" for k, v in list(typos.items())[:5]), _pos(mask),
                                meta={"mapping": typos}))
        counts = value_counts(s.dropna())
        if len(s) >= 100 and 3 <= len(counts) <= 50:
            tokens = NULL_TOKENS | SOFT_NULL_TOKENS
            variants = case_variants(s)
            rare = [v for v, c in counts.items() if c <= max(1, 0.002 * len(s)) and v not in typos
                    and _canonical(str(v)) not in variants and str(v).strip().lower() not in tokens]
            if rare and len(rare) <= len(counts) / 2:
                mask = s.isin(rare)
                issues.append(Issue("Unexpected categories", INFO, [col], int(mask.sum()),
                                    f"`{col}` has {len(rare)} rare value(s), each in 0.2% of rows or fewer. None is spelled like a common one.",
                                    "Nothing to correct. For a model, consider grouping them, because they have few rows.", _ex(rare), _pos(mask),
                                    meta={"rare": rare}, title="Rare categories"))
    return issues


def check_formatting(ctx: Context) -> list[Issue]:
    issues = []
    padded = [c for c in ctx.df.columns if str(c) != _canonical(str(c))]
    if padded:
        issues.append(Issue("Inconsistent formatting", ERROR, padded, len(padded),
                            "Column names contain extra spaces, so `df['name']` fails unexpectedly.",
                            "Trim the names.", ", ".join(repr(c) for c in padded[:5])))
    for col, kind in ctx.kinds.items():
        s = ctx.df[col]
        if not is_text(s):
            continue
        uniques = [u for u in s.dropna().unique() if isinstance(u, str)] if kind in (CATEGORICAL, TEXT) else []
        spaced = [u for u in uniques if u != _canonical(u) and u.strip()]
        if spaced:
            mask = s.isin(spaced)
            issues.append(Issue("Inconsistent formatting", ERROR, [col], int(mask.sum()),
                                f"`{col}` has values with leading, trailing or repeated spaces. They will not match in "
                                "joins and group-bys.", "Trim the spaces.", ", ".join(repr(v) for v in spaced[:5]),
                                _pos(mask)))
        if kind == CATEGORICAL and not ctx.inferred.get(col):
            variants = case_variants(s)
            if variants:
                mask = s.map({u: _canonical(u) in variants for u in uniques}).fillna(False).astype(bool)
                issues.append(Issue("Inconsistent formatting", ERROR, [col], int(mask.sum()),
                                    f"`{col}` writes the same category with different capitals.",
                                    "Use one spelling.",
                                    ", ".join(f"{k!r} → {v!r}" for k, v in list(variants.items())[:5]), _pos(mask),
                                    meta={"mapping": variants}))
    return issues


def identical_columns(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Pairs (first, copy) of columns with equal content."""
    probe = df.head(1_000)
    groups: dict[object, list[str]] = {}
    for col in df.columns:
        if df[col].isna().all():
            continue
        try:
            key = tuple(pd.util.hash_pandas_object(probe[col], index=False))
        except TypeError:
            continue
        groups.setdefault(key, []).append(col)
    same: list[tuple[str, str]] = []
    for cols in groups.values():
        for other in cols[1:]:
            if df[cols[0]].equals(df[other]) and safe_nunique(df[other]) > 1:
                same.append((cols[0], other))
    return same


def check_duplicate_columns(ctx: Context) -> list[Issue]:
    """Identical columns, and numeric columns that are an exact multiple of each other."""
    df, issues = ctx.df, []
    if len(df) < 2:
        return issues
    for a, b in identical_columns(df) if ctx.copies else []:
        if is_saved_index(df[a], a):
            a, b = b, a  # keep the column that means something
        issues.append(Issue("Duplicated columns", ERROR, [a, b], len(df), f"`{b}` is identical to `{a}`.",
                            f"Drop `{b}`.", f"{a} = {b} in every row"))
    numeric = [c for c, k in ctx.kinds.items() if k == NUMERIC and c not in ctx.copies
               and safe_nunique(df[c]) > 10][:60]
    linear: set[tuple[int, int]] = set()
    if len(numeric) > 1:
        sample = df[numeric].astype("float64")
        if len(sample) > 20_000:
            sample = sample.sample(20_000, random_state=0)
        corr = sample.replace([np.inf, -np.inf], np.nan).corr(min_periods=10).abs().to_numpy()
        ranks = sample.rank().corr(min_periods=10).abs().to_numpy()
        running = [df[c].is_monotonic_increasing or df[c].is_monotonic_decreasing for c in numeric]  # clocks and running totals share their order
        linear = set(zip(*np.where(np.triu(corr, 1) > 0.999999)))
        for i, j in zip(*np.where(np.triu(ranks, 1) > 0.9999999)):
            if (i, j) not in linear and not (running[i] and running[j]):
                issues.append(Issue("Potentially duplicated columns", INFO, [numeric[i], numeric[j]], len(df),
                                    f"`{numeric[j]}` puts the rows in exactly the same order as `{numeric[i]}`: one can be computed from the other, "
                                    "such as a logarithm or a logit.", "Keep one. If one of them is the target, the other gives it away.",
                                    f"{numeric[i]} and {numeric[j]}"))
        for i, j in sorted(linear):
            issues.append(Issue("Potentially duplicated columns", INFO, [numeric[i], numeric[j]], len(df),
                                f"`{numeric[j]}` is an exact linear function of `{numeric[i]}`, "
                                "such as the same quantity in another unit.", "Keep one, once you know the relation.", f"{numeric[i]} and {numeric[j]}"))
    return issues


def check_time_axis(ctx: Context) -> list[Issue]:
    if not ctx.times:
        return []
    issues, col = [], ctx.times[0]
    entity = group_labels(ctx.df, ctx.entities)
    r = temporal.analyze(ctx.df, col, entity)
    ordered = r.sorted_within if entity else r.sorted_overall
    if not ordered and (entity or len(ctx.df) >= 30):
        issues.append(Issue("Chronological order", INFO, [col], r.out_of_order,
                            f"Rows are not in time order{f' within each `{entity}`' if entity else ''}.",
                            "Sort before any shift, difference or forward fill.",
                            f"{r.out_of_order:,} step(s) backwards in time", meta={"entity": entity}))
    gaps = r.unexplained
    if len(gaps) and r.step is not None and all(temporal.clock_change(a, "spring") and m * r.step <= pd.Timedelta(hours=1)
                                                for a, m in zip(gaps["after"], gaps["missing"])):
        issues.append(Issue("Missing time intervals", INFO, [col], int(gaps["missing"].sum()),
                            f"{len(gaps):,} missing hour(s), all when the clocks go forward in spring. That hour does not exist, so nothing is lost.",
                            "Nothing to do. Use UTC if you need equal steps.",
                            ", ".join(f"{a} → {b}" for a, b in zip(gaps['after'].head(3), gaps['before'].head(3))), details=gaps, title="Clock change"))
    elif len(gaps):
        issues.append(Issue("Missing time intervals", REVIEW, [col], int(gaps["missing"].sum()),
                            f"{len(gaps):,} unexplained gap(s) in {r.frequency} data. Weekends, session breaks and "
                            "common holidays are already excluded.",
                            "Check whether the source was down or the market was closed. Do not invent rows.",
                            ", ".join(f"{a} → {b}" for a, b in zip(gaps['after'].head(3), gaps['before'].head(3))),
                            details=gaps))
    if r.frequency == "business daily" and r.weekend_rows:
        ts = as_datetime(ctx.df[col])
        issues.append(Issue("Unexpected weekend rows", REVIEW, [col], r.weekend_rows,
                            "Weekday data with a few Saturday or Sunday rows.",
                            "Often a wrong date or a time-zone shift.", _ex(ts[ts.dt.day_of_week >= 5].head(3)), _pos(ts.dt.day_of_week >= 5)))
    return issues


def check_split_time(ctx: Context) -> list[Issue]:
    """A date in one column and the time of day in another: together they are the time axis."""
    if not ctx.times:
        return []
    date = ctx.times[0]
    ts = as_datetime(ctx.df[date]).dropna()
    if ts.empty or (ts != ts.dt.normalize()).any():
        return []
    for other in ctx.times[1:]:  # a complete timestamp is there already
        whole = as_datetime(ctx.df[other]).dropna()
        if (whole != whole.dt.normalize()).any():
            return []
    for col in ctx.df.columns:
        s = ctx.df[col].dropna()
        if col == date or not is_text(ctx.df[col]) or s.empty or not name_tokens(col) & {"time", "hour", "hhmm", "clock"}:
            continue
        clock = s.head(5_000).astype("string").str.strip().str.fullmatch(r"([01]?\d|2[0-3]):[0-5]\d(:[0-5]\d(\.\d+)?)?").fillna(False)
        if clock.all():
            return [Issue("Date and time apart", REVIEW, [date, col], len(s), f"`{date}` holds the day and `{col}` the time of day.",
                          "Join them into one column before sorting, taking differences or looking for gaps.",
                          f"{ctx.df[date].dropna().iloc[0]} and {s.iloc[0]}", meta={"seconds": bool(s.head(5_000).astype("string").str.count(":").eq(2).all())})]
    return []


_EARLIER = {"prev", "previous", "prior", "yesterday", "lag", "lagged", "open", "opening", "start", "initial"}


def check_day_values(ctx: Context) -> list[Issue]:
    """Columns with one value for a whole day in data with many rows a day, such as a closing price.

    The value stands in the first row of the day already, so it must not come from its end.
    """
    df = ctx.df
    panel = temporal.find_panels(df, ctx.times, ctx.entities, limit=1)
    if panel:
        entity, period = panel[0]
        group = [df[entity].to_numpy(), temporal._days(df, period).to_numpy()]
    elif ctx.times:
        entity, period = None, ctx.times[0]
        group = [np.zeros(len(df)), temporal._days(df, period).to_numpy()]
    else:
        return []
    codes = pd.MultiIndex.from_arrays(group).factorize()[0]
    if codes.max() < 9 or np.median(np.bincount(codes[codes >= 0])) < 5:
        return []
    issues, probe = [], codes < 50
    for col, kind in ctx.kinds.items():
        s = df[col]
        if kind != NUMERIC or col in (entity, period) or col in ctx.times or col in ctx.copies or is_identifier(s, col) or is_period_number(s, col) \
                or name_tokens(col) & _EARLIER or numeric_date_kind(s, col):
            continue
        v = s.astype("float64")
        if v[probe].groupby(codes[probe]).nunique().gt(1).mean() > 0.02:
            continue
        g = v.groupby(codes)
        daily, spread = g.first(), g.max() - g.min()
        if daily.notna().sum() < 10 or (spread > 0).mean() > 0.001:
            continue
        owner = pd.Series(group[0]).groupby(codes).first()
        if daily.groupby(owner.to_numpy()).nunique().median() < max(3, 0.2 * len(daily) / owner.nunique()):
            continue  # it hardly changes from day to day: a property, not news of the day
        whose = f"`{entity}` and `{period}`" if entity else "day"
        issues.append(Issue("Possible look-ahead", REVIEW, [col], int(daily.notna().sum()),
                            f"`{col}` has one value per {whose}, and it is there from the first row of the day. Was it known at that moment?",
                            f"If `{col}` is only known at the end of the day, like a closing price, leave it out or use the value of the day before.",
                            _ex(daily.dropna().head(3)), meta={"entity": entity, "period": period, "number": period not in ctx.times}))
    return issues


def check_days(ctx: Context) -> list[Issue]:
    """Does every identifier have the same dates? Works with dates and with day numbers such as date_id."""
    return [_days_of(ctx, *panel) for panel in temporal.find_panels(ctx.df, ctx.times, ctx.entities)]


def _days_of(ctx: Context, entity: str, period: str) -> Issue:
    table, total = temporal.days_table(ctx.df, entity, period)
    meta: dict = {"entity": entity, "period": period, "number": period not in ctx.times}
    more = ""
    usual, fewer, pairs, days = temporal.rows_per_day(ctx.df, entity, period)
    if fewer and period in ctx.times and all(temporal.clock_change(t, "spring") for t in days):
        fewer = 0  # that day has 23 hours
    if usual > 1:
        meta["usual"] = usual
        more = f" Each has {usual:,} rows per date" + (f", but {fewer:,} of {pairs:,} have fewer." if fewer else ".")
    if skipped := temporal.skipped_numbers(ctx.df, period):
        more += f" Nobody has {len(skipped):,} of the numbers in `{period}`: {', '.join(map(str, skipped[:5]))}{' …' if len(skipped) > 5 else ''}."
    short = table[table["missing"] > 0]
    if short.empty:
        return Issue("Missing dates by identifier", REVIEW if usual > 1 and fewer or skipped else INFO, [entity, period], 0,
                     f"All {len(table):,} `{entity}` values have the same {total:,} dates in `{period}`.{more}",
                     "Look at the incomplete dates before computing lags or averages." if usual > 1 and fewer or skipped else
                     "Nothing to do. The code shows how to check it.", f"{total:,} dates each", details=table, meta=meta,
                     title="Same dates for every identifier")
    late, early, gaps = (int((short[c] > 0).sum()) for c in ("days before its first", "days after its last", "gaps in between"))
    how = ", ".join(f"{n:,} {one if n == 1 else many}" for n, one, many in (
        (late, "starts late", "start late"), (early, "ends early", "end early"), (gaps, "has gaps in between", "have gaps in between")) if n)
    return Issue("Missing dates by identifier", REVIEW, [entity, period], int(short["missing"].sum()),
                 f"{len(short):,} of {len(table):,} `{entity}` values {'does' if len(short) == 1 else 'do'} not have all {total:,} dates in `{period}`: {how}.{more}",
                 "Find out why: listed later, delisted, halted, or lost rows? Then keep them all, keep only the complete ones, or keep only "
                 "the dates that all have.",
                 "; ".join(f"{e}: lacks {n}" for e, n in zip(short[entity].head(5), short["missing"].head(5))), details=short.reset_index(drop=True), meta=meta)


CHECKS: list[Callable[[Context], list[Issue]]] = [
    check_missing, check_placeholders, check_saved_index, check_duplicate_rows, check_hidden_copies,
    check_duplicate_ids, check_row_groups, check_unit_errors, check_publication, check_types, check_dates,
    check_impossible, check_outliers, check_categories, check_formatting, check_constant, check_duplicate_columns,
    check_time_axis, check_days, check_split_time, check_day_values,
]


def run_checks(df: pd.DataFrame, target: str | None = None) -> list[Issue]:
    """Run every check, most urgent findings first.

    Rows that are not data are reported once and left out of all other checks. With a 0/1
    ``target``, every column is also measured alone against it.
    """
    if df.empty:
        return []
    issues: list[Issue] = []
    kept = np.arange(len(df))
    try:
        column, extra = structure.non_data_rows(df)
        if len(extra) and len(extra) < len(df):
            kept = np.setdiff1d(kept, extra)
            issues.append(Issue(
                "Summary rows", ERROR, [column], len(extra),
                f"{len(extra):,} row(s) hold a total or a footer in `{column}` instead of an observation. All other findings leave them out.",
                f"Remove them: d.drop_rows({df.index[extra].tolist()!r})" if len(extra) <= 10 else
                "Remove them: d.drop_rows() takes the row numbers that d.rows() shows for this finding.",
                _ex(df[column].iloc[extra]), extra[:MAX_ROWS_KEPT], title="Rows that are not data"))
    except Exception as exc:  # the other checks still run, on all rows
        issues.append(_failed("rows that are not data", exc))
    data = df if len(kept) == len(df) else df.iloc[kept]
    found = _run_wide(data) if df.shape[1] > WIDE else _run_all(data)
    if target is not None and target in data.columns:
        try:
            found += check_target(data, target)
        except Exception as exc:
            found.append(_failed("each column against the target", exc))
    for issue in found:  # positions refer to the full table again
        issue.rows = kept[issue.rows]
    return sorted(issues + found, key=_rank)


def _failed(name: str, exc: Exception) -> Issue:
    return Issue("Check failed", REVIEW, [], 0, f"{name}: {type(exc).__name__}: {' '.join(str(exc).split())[:200]}",
                 "Look at this aspect by hand.", name)


def check_target(df: pd.DataFrame, target: str) -> list[Issue]:
    """Columns that separate a 0/1 target almost alone. A question to ask, never a reason to drop them automatically."""
    from .leaks import AUC_HIGH, is_binary, single_auc

    if not is_binary(df[target]):
        return []
    issues = []
    y = df[target].astype("string").fillna("missing") if is_text(df[target]) else df[target].astype("float64")
    for row in single_auc(df, target).to_dict("records"):
        col, auc, filled = row["column"], row["AUC"], row["AUC of being filled in"]
        question = "possible leak: was this known at prediction time?"
        if auc > AUC_HIGH or auc < 1 - AUC_HIGH:
            text = f"`{col}` alone separates `{target}` with an AUC of {auc:.3f} (0.5 is chance): {question}"
            groups = df[col].groupby(y.to_numpy())
            shown = "; ".join(f"{target}={k if isinstance(k, str) else int(k)}: {_ex(g.dropna().head(1))}" for k, g in groups)
        elif filled > AUC_HIGH or filled < 1 - AUC_HIGH:
            text = f"Whether `{col}` is filled in separates `{target}` with an AUC of {filled:.3f} (0.5 is chance): {question}"
            rate = df[col].notna().groupby(y.to_numpy()).mean()
            shown = "; ".join(f"{target}={k if isinstance(k, str) else int(k)}: filled in {100 * v:.0f}% of rows" for k, v in rate.items())
        else:
            continue
        issues.append(Issue("Possible leak", REVIEW, [col], row["rows"], text,
                            f"Find out when `{col}` is recorded. If that is after the outcome, leave it out of the model yourself: nothing was dropped.", shown))
    return issues


def _run_all(df: pd.DataFrame) -> list[Issue]:
    issues: list[Issue] = []
    ctx = Context(df, {}, [], [], {}, np.zeros(len(df), dtype=bool))

    def attempt(name: str, make: Callable[[], object]) -> object:
        """Run one part. If it breaks, say so in the findings and carry on with the others."""
        try:
            return make()
        except Exception as exc:  # any surprise in the data must not hide the other findings
            issues.append(_failed(name, exc))
            return None

    ctx.kinds = attempt("column types", lambda: kinds(df)) or {}  # type: ignore[assignment]
    ctx.times = attempt("date columns", lambda: find_time_columns(df)) or []  # type: ignore[assignment]
    ctx.entities = attempt("identifiers", lambda: find_entity_columns(df)) or []  # type: ignore[assignment]
    ctx.inferred = attempt("text columns", lambda: {c: infer_text_type(df[c]) for c in df.columns if is_text(df[c])}) or {}  # type: ignore[assignment]
    dup = attempt("duplicate rows", lambda: duplicate_mask(df))
    ctx.dup = ctx.dup if dup is None else dup  # type: ignore[assignment]
    ctx.copies = attempt("identical columns", lambda: {b for _, b in identical_columns(df)}) or set()  # type: ignore[assignment]
    for check in CHECKS:
        issues += attempt(check.__name__.removeprefix("check_").replace("_", " "), lambda c=check: c(ctx)) or []  # type: ignore[operator, misc]
    return issues


def _run_wide(df: pd.DataFrame) -> list[Issue]:
    """Very wide tables: missing values everywhere, the other checks on evenly spaced columns."""
    keep = sorted({*range(20), *np.linspace(0, df.shape[1] - 1, WIDE - 20).astype(int).tolist()})
    part = [i for i in _run_all(df.iloc[:, keep]) if i.check not in ("Missing values", "Empty columns", "Blank rows", "Duplicate rows",
                                                                        "Copies hidden by an identifier", "Rows that belong together")]
    ctx = Context(df, {}, [], [], {}, np.zeros(len(df), dtype=bool))
    note = Issue("Many columns", INFO, [], df.shape[1],
                 f"{df.shape[1]:,} columns: missing values were counted in all of them, the other checks looked at {len(keep)} "
                 "evenly spaced ones.", "Select the columns you need, or transpose or unpivot the table.", f"{df.shape[1]:,} columns")
    return [*check_missing(ctx), *part, note]


def summarize(issues: list[Issue], limit: int = 4) -> list[Issue]:
    """Merge the same finding in more than ``limit`` columns into one, with a table of the columns."""
    groups: dict[tuple[str, ...], list[Issue]] = {}
    for issue in issues:
        groups.setdefault((issue.check, issue.severity, issue.priority, issue.title), []).append(issue)
    out = []
    for (check, severity, priority, title), group in groups.items():
        if len(group) <= limit or check in ("Impossible values", "Unit errors", "Possible leak", "Possible look-ahead"):
            out.extend(group)
            continue
        columns = list(dict.fromkeys(c for i in group for c in i.columns))
        rows = np.unique(np.concatenate([i.rows for i in group]))[:MAX_ROWS_KEPT].astype(int)
        details = pd.DataFrame({"columns": [", ".join(map(str, i.columns)) for i in group], "observations": [i.count for i in group],
                                "examples": [i.examples for i in group], "finding": [i.message.replace("`", "") for i in group]})
        treatment, codes = group[0].treatment, [i.meta["code"] for i in group if "code" in i.meta]
        if len({i.treatment for i in group}) > 1:
            treatment += " The other columns need the same step."
        if len(codes) > 1:
            treatment += " d.rows() on this finding prints the code for all of them."
        out.append(Issue(check, severity, columns, sum(i.count for i in group),
                         f"The same finding in {len(group)} columns or pairs. The first: {group[0].message}", treatment,
                         group[0].examples, rows, details.sort_values("observations", ascending=False, kind="stable").reset_index(drop=True),
                         meta={"parts": group} | ({"code": "\n".join(codes)} if codes else {}), priority=priority, title=title))
    return sorted(out, key=_rank)


def issues_table(issues: list[Issue], n_rows: int) -> pd.DataFrame:
    """Flat table of findings, for display or export."""
    return pd.DataFrame([{
        "priority": i.priority, "verdict": i.severity, "problem": i.label,
        "columns": ", ".join(map(str, i.columns[:4])) + (f" +{len(i.columns) - 4}" if len(i.columns) > 4 else ""),
        "observations": i.count, "% of rows": round(100 * (i.meta.get("rows_affected", i.count)) / max(n_rows, 1), 2),
        "examples": i.examples, "recommended treatment": i.treatment.replace("`", ""), "explanation": i.message.replace("`", ""),
        "why it matters": why(i), "code": i.code,
    } for i in issues])
