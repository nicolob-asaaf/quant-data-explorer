"""Structure of a dataset: column kinds, summaries, natural key and a plain-language overview."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd

from .parsing import (
    ENTITY_TOKENS, ID_TOKENS, TIME_TOKENS, holds_lists, infer_text_type, is_period_number, is_row_number, is_text, name_tokens, numeric_date_kind, safe_nunique,
)

#: Names of columns that complete a key next to an identifier or date.
KEY_TOKENS = {"strike", "tenor", "level", "flag", "type", "hour", "period", "line", "seq", "sequence", "side", "field"}
WIDE = 400  # above this many columns, detailed checks run on a sample of the columns

NUMERIC, CATEGORICAL, DATETIME, BOOLEAN, TEXT = "numeric", "categorical", "datetime", "boolean", "text"


def column_kind(s: pd.Series, nunique: int | None = None) -> str:
    """Classify by stored type. 'text' means strings with too many distinct values to be categories."""
    dtype = s.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return DATETIME
    if pd.api.types.is_numeric_dtype(dtype):
        return NUMERIC
    if isinstance(dtype, pd.CategoricalDtype):
        return CATEGORICAL
    if pd.api.types.is_timedelta64_dtype(dtype):
        return TEXT
    n = safe_nunique(s) if nunique is None else nunique
    return CATEGORICAL if n <= 50 or n <= 0.05 * max(int(s.notna().sum()), 1) else TEXT


def kinds(df: pd.DataFrame) -> dict[str, str]:
    return {c: column_kind(df[c]) for c in df.columns}


def columns_of(df: pd.DataFrame, *wanted: str) -> list[str]:
    return [c for c, k in kinds(df).items() if k in wanted]


def looks_like(s: pd.Series, kind: str | None = None) -> str:
    """Hint when the stored type hides another type, else an empty string."""
    kind = kind or column_kind(s)
    if kind in (CATEGORICAL, TEXT) and is_text(s):
        inferred = infer_text_type(s)
        return f"{inferred} stored as text" if inferred else ""
    if kind == NUMERIC:
        date_kind = numeric_date_kind(s, s.name)
        if date_kind == "YYYYMMDD":
            return "date as YYYYMMDD number"
        if date_kind == "excel":
            return "date as Excel day number"
        if is_row_number(s):
            return "row number"
        if date_kind:
            return f"epoch timestamp ({date_kind})"
        values = s.dropna()
        if len(values) and values.isin([0, 1]).all() and values.nunique() == 2:
            return "0/1 flag"
    return ""


def _short(value: float) -> str:
    return f"{value:,.0f}" if float(value).is_integer() and abs(value) < 1e15 else f"{value:,.6g}"


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: type, missingness, cardinality, range and an example."""
    rows, n = [], max(len(df), 1)
    for col in df.columns:
        s = df[col]
        nunique, missing = safe_nunique(s), int(s.isna().sum())
        kind = column_kind(s, nunique)
        lo = hi = ""
        if kind in (NUMERIC, DATETIME) and missing < len(s):
            lo, hi = s.min(), s.max()
            if kind == DATETIME:
                lo, hi = str(lo), str(hi)
            else:
                lo, hi = _short(lo), _short(hi)
        example = s.dropna().head(1)
        rows.append({
            "column": col, "kind": kind, "dtype": str(s.dtype), "looks like": looks_like(s, kind),
            "missing": missing, "missing %": round(100 * missing / n, 2),
            "unique": nunique, "unique %": round(100 * nunique / n, 2),
            "min": lo, "max": hi, "example": str(example.iloc[0])[:60] if len(example) else "",
        })
    return pd.DataFrame(rows)


def describe_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics with tails and shape, one row per numeric column."""
    cols = columns_of(df, NUMERIC)
    if not cols:
        return pd.DataFrame()
    out = {}
    for col in cols:
        v = df[col].dropna().astype("float64")
        v = v[np.isfinite(v)]
        if v.empty:
            continue
        q = v.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        spread = v.std()
        shaped = len(v) > 3 and spread > 0
        out[col] = {
            "count": len(v), "mean": v.mean(), "std": spread, "min": v.min(), "1%": q[0.01], "5%": q[0.05],
            "25%": q[0.25], "50%": q[0.5], "75%": q[0.75], "95%": q[0.95], "99%": q[0.99], "max": v.max(),
            "skew": v.skew() if shaped else np.nan, "excess kurtosis": v.kurt() if shaped else np.nan,
            "zeros": int((v == 0).sum()), "negatives": int((v < 0).sum()),
        }
    return pd.DataFrame(out).T


def describe_categorical(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for col in columns_of(df, CATEGORICAL, TEXT, BOOLEAN):
        counts = value_counts(df[col])
        if counts.empty:
            continue
        rows[col] = {
            "count": int(counts.sum()), "unique": len(counts), "most common": str(counts.index[0])[:60],
            "frequency": int(counts.iloc[0]), "share %": round(100 * counts.iloc[0] / counts.sum(), 2),
            "least common": str(counts.index[-1])[:60], "seen once": int((counts == 1).sum()),
        }
    return pd.DataFrame(rows).T


def value_counts(s: pd.Series) -> pd.Series:
    try:
        return s.value_counts()
    except TypeError:
        return s.astype(str).value_counts()


# --------------------------------------------------------------------------- keys and roles
def _is_unique(s: pd.Series) -> bool:
    try:
        return not s.head(2_000).duplicated().any() and bool(s.is_unique)
    except TypeError:
        return False


def duplicate_mask(df: pd.DataFrame, subset: list[str] | None = None, keep: str | bool = "first") -> np.ndarray:
    if subset is None:  # one unique column proves that no row repeats, without hashing the whole table
        for col in df.columns:
            if name_tokens(col) & (ID_TOKENS | TIME_TOKENS) and _is_unique(df[col]):
                return np.zeros(len(df), dtype=bool)
    try:
        return df.duplicated(subset=subset, keep=keep).to_numpy()  # type: ignore[arg-type]
    except TypeError:  # unhashable cells such as lists
        return df.astype(str).duplicated(subset=subset, keep=keep).to_numpy()  # type: ignore[arg-type]


def find_time_columns(df: pd.DataFrame) -> list[str]:
    """Columns that hold dates or timestamps, most plausible first (whatever type they are stored as)."""
    scored = []
    for pos, col in enumerate(df.columns):
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            score = 3.0
        elif is_text(s) and infer_text_type(s, sample=1_000) == "datetime":
            score = 2.0
        elif numeric_date_kind(s, col):
            score = 1.0
        else:
            continue
        tokens = name_tokens(col)
        score += 2.0 if tokens & {"date", "datetime", "timestamp", "ts", "time"} else 0.0
        score -= 1.5 if tokens & {"expiry", "maturity", "birth", "created", "updated", "settlement", "end", "sign", "signup", "opened", "dob"} else 0.0
        score -= 2.5 if tokens & {"published", "publication", "available", "release", "released", "announced", "filed", "vintage"} else 0.0
        scored.append((-score, pos, col))
    return [c for _, _, c in sorted(scored)]


def find_entity_columns(df: pd.DataFrame) -> list[str]:
    """Repeating identifiers such as ticker: columns that split the data into parallel series."""
    n = len(df)
    if n < 4:
        return []
    scored = []
    for pos, col in enumerate(df.columns):
        s = df[col]
        tokens = name_tokens(col)
        if pd.api.types.is_float_dtype(s) or pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        named = bool(tokens & (ENTITY_TOKENS | ID_TOKENS))
        if pd.api.types.is_numeric_dtype(s) and not tokens & ID_TOKENS:
            continue
        if is_period_number(s, col) or tokens & {"date", "time", "day"} and not tokens & ENTITY_TOKENS:
            continue  # date_id and time_id number the days, not the assets
        if not named or (is_text(s) and infer_text_type(s, sample=500) in ("datetime", "numeric", "boolean")):
            continue
        u = safe_nunique(s)
        if 2 <= u <= n / 2:
            strong = tokens & {"ticker", "symbol", "sym", "isin", "cusip", "sedol", "figi", "ric", "id", "instrument"}
            scored.append((0 if strong else 1, pos, col))
    return [c for _, _, c in sorted(scored)]


def near_key(df: pd.DataFrame) -> tuple[str, int] | None:
    """An identifier that is at least 80% unique but repeats: (column, repeated values)."""
    clean = df.loc[~duplicate_mask(df)]
    times = None
    for col in df.columns:
        s = clean[col]
        if not name_tokens(col) & (ID_TOKENS | ENTITY_TOKENS) or pd.api.types.is_float_dtype(s) or len(s) < 5 or holds_lists(s):
            continue
        times = find_time_columns(df) if times is None else times
        unique = safe_nunique(s)
        if col not in times and 0.8 * len(s) <= unique < int(s.notna().sum()):
            return col, int(s.notna().sum()) - unique
    return None


def find_key(df: pd.DataFrame, max_size: int = 3, max_candidates: int = 8) -> list[str] | None:
    """Smallest set of columns that identifies a row, ignoring exact duplicate rows.

    Continuous measurements are never proposed: they are usually unique by accident.
    """
    if df.empty or df.shape[1] < 2:
        return None
    clean = df.loc[~duplicate_mask(df)]
    n = len(clean)
    if n < 2:
        return None
    times, entities = find_time_columns(df), find_entity_columns(df)
    if df.shape[1] > WIDE:
        clean, df = clean.iloc[:, :WIDE], df.iloc[:, :WIDE]
    if near_key(df):
        return None  # a broken identifier matters more than an accidental combination
    candidates = []
    for pos, col in enumerate(df.columns):
        s, tokens = clean[col], name_tokens(col)
        if is_row_number(s) and not tokens & ID_TOKENS and (str(col).startswith("Unnamed") or tokens & {"index", "row"}):
            continue  # a saved index says nothing about what a row is
        clock = pd.api.types.is_integer_dtype(s) and tokens & {"second", "seconds", "minute", "minutes", "hour", "bucket", "slot"}
        roleless = (not clock and not is_period_number(s, col) and col not in times and col not in entities and not is_row_number(df[col])
                    and not tokens & (ID_TOKENS | ENTITY_TOKENS | TIME_TOKENS | KEY_TOKENS))
        if s.isna().mean() > 0.05 or (roleless and pd.api.types.is_numeric_dtype(s)):
            continue
        priority = 0 if tokens & ID_TOKENS else 2 if is_row_number(df[col]) else 1 if col in entities else 2 if col in times else 3
        candidates.append((priority, pos, col))
    names = [c for _, _, c in sorted(candidates)[:max_candidates]]
    probe = clean.head(20_000)
    for size in range(1, max_size + 1):
        for combo in combinations(names, size):
            subset = list(combo)
            named = any(name_tokens(c) & (ID_TOKENS | ENTITY_TOKENS | {"strike"}) or is_row_number(df[c]) for c in combo)
            named = named or any(c in times for c in combo) and any(is_period_number(clean[c], c) for c in combo)
            if not named and not (size == 1 and combo[0] in times):
                continue
            if duplicate_mask(probe, subset).any():
                continue
            if len(probe) == n or not duplicate_mask(clean, subset).any():
                return subset
    return None


# --------------------------------------------------------------------------- overview
@dataclass
class Overview:
    rows: int
    columns: int
    memory_mb: float
    missing_cells: int
    missing_pct: float
    duplicate_rows: int
    kinds: dict[str, str]
    time_columns: list[str]
    entity_columns: list[str]
    key: list[str] | None
    summary: pd.DataFrame
    sentences: list[str] = field(default_factory=list)


def overview(df: pd.DataFrame) -> Overview:
    """Everything needed for the first look at a dataset. Footers and totals are left out of the figures."""
    from .structure import non_data_rows

    total, memory = len(df), float(df.memory_usage(deep=True).sum() / 1e6)
    _, extra = non_data_rows(df)
    if len(extra):
        df = df.drop(df.index[extra]) if df.index.is_unique else df[~np.isin(np.arange(total), extra)]
    summary = column_summary(df)
    cells = max(df.size, 1)
    missing = int(df.isna().to_numpy().sum()) if df.size else 0
    result = Overview(
        rows=total, columns=df.shape[1], memory_mb=memory,
        missing_cells=missing, missing_pct=100 * missing / cells,
        duplicate_rows=int(duplicate_mask(df).sum()) if len(df) else 0,
        kinds=dict(zip(summary["column"], summary["kind"])) if len(summary) else {},
        time_columns=find_time_columns(df), entity_columns=find_entity_columns(df),
        key=find_key(df), summary=summary,
    )
    result.sentences = _describe(df, result)
    if len(extra):
        verb = "row is" if len(extra) == 1 else "rows are"
        result.sentences.insert(1, f"{len(extra):,} {verb} not data but footers or totals. They are left out of these figures.")
    return result


def _describe(df: pd.DataFrame, o: Overview) -> list[str]:
    if df.empty:
        return ["The dataset has no rows."]
    out = []
    counts = pd.Series(o.kinds).value_counts()
    mix = ", ".join(f"{v} {k}" for k, v in counts.items())
    out.append(f"{o.rows:,} rows and {o.columns} columns ({mix}).")
    if o.key:
        key = " + ".join(f"`{k}`" for k in o.key)
        suffix = " once exact duplicate rows are set aside" if o.duplicate_rows else ""
        out.append(f"Each row is identified by {key}{suffix}.")
    elif near := near_key(df):
        out.append(f"`{near[0]}` almost identifies a row, but {near[1]:,} row(s) reuse an earlier value.")
    else:
        out.append("No identifier was recognised, so check what one row represents.")
    if df.shape[1] > max(50, 3 * len(df)) or _names_are_dates(df):
        out.append("There are dates or many series across the columns: this may be easier to use transposed (d.transpose()) or unpivoted.")
    if o.time_columns:
        from .parsing import as_datetime

        col = o.time_columns[0]
        ts = as_datetime(df[col]).dropna()
        if len(ts):
            out.append(f"`{col}` runs from {_date(ts.min())} to {_date(ts.max())} "
                       f"with {ts.nunique():,} distinct timestamps.")
    if o.entity_columns:
        col = o.entity_columns[0]
        n = safe_nunique(df[col])
        shape = "a panel: " if o.time_columns else ""
        from .temporal import days_table, find_panels

        same = ""
        for panel in find_panels(df, o.time_columns, o.entity_columns, limit=1):
            if panel[0] == col:
                table, total = days_table(df, *panel)
                short = int((table["missing"] > 0).sum())
                same = f" {short:,} of them lack{'s' if short == 1 else ''} some of the {total:,} dates in `{panel[1]}`." if short else f" All have the same {total:,} dates in `{panel[1]}`."
        out.append(f"The data looks like {shape}{n:,} distinct `{col}` values, "
                   f"{len(df) / n:,.0f} rows each on average.{same}")
    hidden = o.summary[o.summary["looks like"].str.contains("stored as text|YYYYMMDD|epoch|Excel")]
    if len(hidden):
        items = ", ".join(f"`{r['column']}` ({r['looks like']})" for _, r in hidden.head(5).iterrows())
        out.append(f"Some columns are not stored as what they are: {items}.")
    if o.missing_cells:
        worst = o.summary.sort_values("missing", ascending=False).iloc[0]
        out.append(f"{o.missing_pct:.2g}% of cells are missing; `{worst['column']}` is the worst "
                   f"at {worst['missing %']:.3g}%.")
    else:
        out.append("No cells are marked as missing, but check Data Quality for placeholder values.")
    if len(df) <= 2_000_000 and df.shape[1] <= WIDE:
        from .structure import hidden_copies

        hidden = hidden_copies(df, o.time_columns)
        if hidden and hidden.count > 2 * hidden.expected:
            out.append(f"{hidden.count:,} rows repeat an earlier row once {', '.join(f'`{c}`' for c in hidden.ignored)} is ignored.")
    if o.duplicate_rows:
        out.append(f"{o.duplicate_rows:,} row{'s repeat' if o.duplicate_rows != 1 else ' repeats'} an earlier row exactly.")
    return out


def _names_are_dates(df: pd.DataFrame) -> bool:
    names = pd.Series(df.columns[1:201], dtype="str")
    return len(names) >= 5 and infer_text_type(names) == "datetime"


def _date(t: pd.Timestamp) -> str:
    return str(t.date()) if t == t.normalize() else str(t.floor("s"))
