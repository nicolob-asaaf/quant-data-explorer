"""Relations between rows: hidden copies, groups, unit slips and publication dates.

Only analysis lives here. :mod:`qde.quality` turns the results into findings.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .parsing import (
    ENTITY_TOKENS, ID_TOKENS, TIME_TOKENS, as_datetime, infer_text_type, is_row_number, is_text, name_tokens, parse_datetime, parse_numeric,
    safe_nunique,
)
from .profiling import duplicate_mask, find_time_columns

GROUP_TOKENS = {"day", "date", "week", "month", "session", "group", "household", "patient", "match", "event", "batch", "loan", "order"}


FOOTER_WORDS = {"total", "totals", "subtotal", "sum", "average", "mean", "grand", "source", "sources", "note", "notes"}
SUMMARY_WORDS = {"total", "totals", "grand total", "subtotal", "sum", "average", "mean"}


# --------------------------------------------------------------------------- 0. rows that are not data
def non_data_rows(df: pd.DataFrame) -> tuple[str, np.ndarray]:
    """(column, positions) of footers and totals between the data.

    A footer has text where the other rows have an identifier, and almost nothing in the
    other columns. A row with an ordinary identifier and many gaps is a real row. Totals
    in the last five rows count even when they are filled in.
    """
    n, width = df.shape
    none = "", np.array([], dtype=int)
    if n < 5:
        return none
    column, found = "", set()
    for col in df.columns[:5]:  # the word Total at the foot of the table
        tail = df[col].tail(5)
        hit = tail.map(lambda v: isinstance(v, str) and v.strip().rstrip(":").casefold() in SUMMARY_WORDS).to_numpy(dtype=bool)
        if n > 5 and hit.any() and int(df[col].isin(tail[hit]).sum()) <= 5:
            column, found = col, set((np.flatnonzero(hit) + n - len(tail)).tolist())
            break
    if width >= 3:
        empty = df.isna().to_numpy().sum(axis=1)
        few = np.flatnonzero((empty >= max(2, 0.8 * (width - 1))) & (empty < width))
        if 0 < len(few) <= max(min(10, 0.2 * n), 0.01 * n) and np.median(empty) <= 0.5 * width:
            named = [c for c in df.columns if name_tokens(c) & (ID_TOKENS | ENTITY_TOKENS)]
            for col in list(dict.fromkeys([*named, *df.columns[:3]])):
                if not is_text(df[col]):
                    continue
                values = df[col].iloc[few]
                others = df[col].drop(df.index[few]) if df.index.is_unique else df[col]
                others = others.dropna().head(5_000)
                odd = _not_like(values, others)
                if odd.any():
                    column = column or col
                    found |= set(few[odd].tolist())
                    break
    return (column, np.array(sorted(found), dtype=int)) if found else none


def _not_like(values: pd.Series, others: pd.Series) -> np.ndarray:
    """Which values are sentences or totals, although the column holds identifiers?"""
    text = values.astype("string")
    filled = text.notna().to_numpy(dtype=bool)
    if others.empty or not filled.any():
        return np.zeros(len(values), dtype=bool)
    kind = infer_text_type(others)
    if kind == "numeric":
        return filled & parse_numeric(values).values.isna().to_numpy(dtype=bool)
    if kind == "datetime":
        return filled & parse_datetime(values).values.isna().to_numpy(dtype=bool)

    def sentence(s: pd.Series) -> np.ndarray:
        return s.str.strip().str.contains(r"\s", regex=True).fillna(False).to_numpy(dtype=bool)

    def footer(s: pd.Series) -> np.ndarray:
        return s.str.strip().str.casefold().str.extract(r"^([a-z]+)")[0].isin(FOOTER_WORDS).to_numpy(dtype=bool)

    usual = others.astype("string")
    out = np.zeros(len(values), dtype=bool)
    for looks in (sentence, footer):
        if looks(usual).mean() < 0.01:
            out |= looks(text)
    return out & filled


# --------------------------------------------------------------------------- 1. hidden copies
@dataclass
class HiddenCopies:
    ignored: list[str]
    count: int  # rows that repeat an earlier row once the identifiers are ignored
    expected: int  # repeats that independent columns would show by chance
    rows: np.ndarray  # every row involved, each copy next to its original


def unique_identifiers(df: pd.DataFrame, times: list[str]) -> list[str]:
    """Columns with a different value in every row that label the row: not dates, not measurements."""
    out = []
    for col in df.columns:
        s = df[col]
        if col in times or pd.api.types.is_float_dtype(s) or pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        if s.head(1_000).duplicated().any() or s.isna().any() or not s.is_unique:
            continue
        if name_tokens(col) & (ID_TOKENS | {"row", "index", "no", "number", "nr", "record"}) or is_row_number(s) or is_text(s) or safe_nunique(s) > 20:
            out.append(col)
    return out


def hidden_copies(df: pd.DataFrame, times: list[str]) -> HiddenCopies | None:
    """Rows that are equal in everything except their identifiers."""
    if len(df) < 2:
        return None
    ignored = unique_identifiers(df, times)
    rest = [c for c in df.columns if c not in ignored]
    if not ignored or len(rest) < 2:
        return None
    # Narrow down with one column after another: most tables are settled after the first.
    positions = np.arange(len(df))
    for col in sorted(rest, key=lambda c: 0 if pd.api.types.is_float_dtype(df[c]) else 1)[:3]:
        positions = positions[df[col].iloc[positions].duplicated(keep=False).to_numpy()]
        if not len(positions):
            return None
    part = df[rest].iloc[positions]
    every = duplicate_mask(part, keep=False)
    count = int(duplicate_mask(part).sum())
    if not count:
        return None
    rng = np.random.default_rng(0)
    probe = df[rest].sample(50_000, random_state=0) if len(df) > 50_000 else df[rest]
    free: list[str] = []  # columns that are not determined by the ones before them
    distinct = 1
    for col in rest:
        combinations = int((~duplicate_mask(probe[[*free, col]])).sum())
        if combinations > distinct:
            free.append(col)
            distinct = combinations
    shuffled = pd.DataFrame({c: probe[c].to_numpy()[rng.permutation(len(probe))] for c in free or rest})
    expected = int(duplicate_mask(shuffled).sum() * len(df) / len(probe))
    involved = positions[every]
    order = pd.util.hash_pandas_object(df[rest].iloc[involved], index=False).to_numpy()
    first = pd.Series(involved).groupby(order).transform("min").to_numpy()
    return HiddenCopies(ignored, count, expected, involved[np.lexsort((involved, first))])


# --------------------------------------------------------------------------- 2. rows that belong together
@dataclass
class RowGroups:
    key: str
    groups: int
    single: int  # keys with only one row
    shared: list[str]
    changing: list[str]
    partner: str | None = None  # the column that tells the rows of a group apart
    alone: dict[str, int] = field(default_factory=dict)  # partner value of the keys with only one row
    sampled: bool = False


def row_groups(df: pd.DataFrame, times: list[str], max_rows: int = 200_000) -> RowGroups | None:
    """A repeating key whose rows are mostly identical, such as one day seen by two countries."""
    n = len(df)
    if n < 20 or df.shape[1] < 4:
        return None
    candidates = []
    for pos, col in enumerate(df.columns):
        s = df[col]
        if pd.api.types.is_float_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        named = bool(name_tokens(col) & (ID_TOKENS | ENTITY_TOKENS | TIME_TOKENS | GROUP_TOKENS)) or col in times
        unique = safe_nunique(s)
        if (5 if named else 20) <= unique <= 0.9 * n:
            candidates.append((not named, pos, col))
    best: tuple[int, int, RowGroups] | None = None
    for _, _, key in sorted(candidates)[:10]:
        codes, _ = pd.factorize(df[key])
        sizes = np.bincount(codes[codes >= 0])
        if sizes[sizes > 1].sum() < 0.2 * n:
            continue
        keep = codes >= 0
        sampled = n > max_rows
        if sampled:  # whole groups, chosen at random
            chosen = np.zeros(len(sizes), dtype=bool)
            order = np.random.default_rng(0).permutation(len(sizes))
            chosen[order[: max(2, int(np.searchsorted(np.cumsum(sizes[order]), max_rows)))]] = True
            keep = keep & chosen[np.maximum(codes, 0)]
        use = keep & (sizes[np.maximum(codes, 0)] > 1)
        label = codes[use]
        shared, changing = [], []
        for col in df.columns:
            if col == key:
                continue
            values, uniques = pd.factorize(df[col].iloc[np.flatnonzero(use)], use_na_sentinel=False)
            share = np.bincount(values) / len(values)
            if (share**2).sum() > 0.8:
                continue  # nearly constant everywhere, so being equal within a group says nothing
            ordered = pd.Series(values).groupby(label)
            same = float((ordered.min() == ordered.max()).mean())
            if same >= 0.95 and same > (share**2).sum() + 0.2:
                shared.append(col)
            elif same < 0.95:
                changing.append(col)
        if len(shared) < 2 or len(shared) <= len(changing) or not changing:
            continue
        rank = (len(shared), len(sizes))
        if best is None or rank > best[:2]:
            best = (*rank, RowGroups(key, len(sizes), int((sizes == 1).sum()), shared, changing, sampled=sampled))
    if best is None:
        return None
    found = best[2]
    for col in found.changing:
        if 2 <= safe_nunique(df[col]) <= 20 and not duplicate_mask(df[[found.key, col]]).any():
            found.partner = col
            lonely = ~df[found.key].duplicated(keep=False)
            found.alone = {str(k): int(v) for k, v in df.loc[lonely, col].value_counts().items()}
            break
    return found


# --------------------------------------------------------------------------- 3. unit errors
FACTORS = (10.0, 100.0, 1000.0)
TOLERANCE = np.log(1.45)  # real ratios to the median were 86 to 117 for an error of 100


def unit_errors(df: pd.DataFrame, column: str, time: str, entity: str | None) -> pd.DataFrame:
    """Values about 10, 100 or 1,000 times off that return to normal at once.

    Compared with the three values before and after in time, within the same identifier.
    Columns that often jump that far by themselves are left alone.
    """
    empty = pd.DataFrame()
    raw = df[column].to_numpy(dtype="float64", na_value=np.nan)
    good = np.isfinite(raw) & (raw > 0)
    if good.sum() < 10 or good.sum() < 0.8 * np.isfinite(raw).sum():
        return empty
    ts = as_datetime(df[time])
    good &= ts.notna().to_numpy()
    group = pd.factorize(df[entity])[0] if entity else np.zeros(len(df), dtype=int)
    good &= group >= 0
    pos = np.flatnonzero(good)
    pos = pos[np.lexsort((pos, ts.to_numpy()[pos], group[pos]))]
    v, g = np.log(raw[pos]), group[pos]
    n = len(v)
    if n < 10:
        return empty
    step = np.abs(np.diff(v))
    inside = g[1:] == g[:-1]
    big = np.r_[False, (step > np.log(10) - TOLERANCE) & inside]  # a jump into row i
    if not big.any():
        return empty
    usual = pd.Series(step[inside]).groupby(g[1:][inside])
    q95, mid = usual.quantile(0.95), usual.median()
    candidates = np.unique(np.concatenate([np.flatnonzero(big), np.flatnonzero(big) - 1]))
    if len(candidates) > max(20, 0.05 * n):
        return empty
    rows: list[dict] = []
    hits: list[int] = []
    for i in candidates:
        if q95.get(g[i], np.inf) > np.log(10) / 3:
            continue  # this series jumps by itself
        lo = [j for j in range(max(0, i - 3), i) if g[j] == g[i]]
        hi = [j for j in range(i + 1, min(n, i + 4)) if g[j] == g[i]]
        if not lo and len(hi) < 3 or not hi and len(lo) < 3:
            continue
        before = np.median(v[lo]) if lo else np.nan
        after = np.median(v[hi]) if hi else np.nan
        if lo and hi and abs(before - after) > np.log(2):
            continue  # it does not come back, as after a split
        around = float(np.nanmean([before, after]))
        off = v[i] - around
        factor = min((s * np.log(f) for f in FACTORS for s in (1, -1)), key=lambda x: abs(off - x))
        slack = min(TOLERANCE, max(np.log(1.1), 6 * 1.05 * mid.get(g[i], 0.0) + q95.get(g[i], 0.0)))
        if abs(off - factor) > slack:
            continue
        near = v[lo[-1]] if lo else np.nan, v[hi[0]] if hi else np.nan
        power = float(np.exp(factor))
        power = float(round(power)) if power > 1 else 1 / round(1 / power)
        value = raw[pos[i]]
        hits.append(int(i))
        rows.append({"position": int(pos[i]), "row": df.index[pos[i]], **({entity: df[entity].iloc[pos[i]]} if entity else {}),
                     time: df[time].iloc[pos[i]], "before": np.exp(near[0]), "value": value, "after": np.exp(near[1]),
                     "ratio": float(np.exp(off)), "likely factor": power, "corrected": value / power})
    # A series with other jumps of this size, such as order sizes, does this by itself.
    marked = np.zeros(n + 1, dtype=bool)
    marked[hits] = True
    unexplained = big & ~marked[:-1] & ~np.r_[False, marked[:-2]]
    jumps = np.bincount(g[unexplained], minlength=g.max() + 1)
    found = np.bincount(g[marked[:-1]], minlength=g.max() + 1)
    rows = [r for r, i in zip(rows, hits) if jumps[g[i]] <= max(1, found[g[i]] // 2)]
    return pd.DataFrame(rows).sort_values("position").reset_index(drop=True) if rows else empty


# --------------------------------------------------------------------------- 4. publication dates
PUBLISHED = {"published", "publication", "publish", "pub", "available", "availability", "release", "released", "announce", "announced",
             "announcement", "reported", "filed", "filing", "known", "knowledge", "vintage", "disclosed"}
NOT_EVENTS = {"expiry", "expiration", "maturity", "settlement", "due", "birth", "created", "updated", "end"}


@dataclass
class Publication:
    event: str
    published: str
    median: pd.Timedelta
    maximum: pd.Timedelta
    before: int  # rows published before their own date
    delayed: np.ndarray  # positions, longest delay first
    entity: str | None

    def code(self) -> str:
        """A join that only uses what was known at the time."""
        by = f", by={self.entity!r}" if self.entity else ""
        return (
            "# left is your table with its own date, table is this data\n"
            f"left[{self.event!r}] = pd.to_datetime(left[{self.event!r}])\n"
            f"table[{self.published!r}] = pd.to_datetime(table[{self.published!r}])\n"
            f"joined = pd.merge_asof(\n    left.sort_values({self.event!r}),\n"
            f"    table.rename(columns={{{self.event!r}: {self.event + '_of_value'!r}}}).sort_values({self.published!r}),\n"
            f"    left_on={self.event!r}, right_on={self.published!r}{by},\n"
            "    direction='backward',        # the latest value already published\n"
            "    allow_exact_matches=False,   # same day may be too late: drop this line if the time of day is known\n)"
        )


def publication(df: pd.DataFrame, times: list[str] | None = None, entities: list[str] | None = None) -> Publication | None:
    """The delay between an event date and the date its value became known."""
    times = find_time_columns(df) if times is None else times
    known = [c for c in times if name_tokens(c) & PUBLISHED]
    events = [c for c in times if c not in known and not name_tokens(c) & NOT_EVENTS]
    if not known or not events:
        return None
    event, published = events[0], known[0]
    delay = (as_datetime(df[published]) - as_datetime(df[event])).reset_index(drop=True)
    valid = delay.dropna()
    if valid.empty or not (valid > pd.Timedelta(0)).any():
        return None
    order = valid.sort_values(ascending=False, kind="stable")
    entity = next((e for e in entities or [] if e not in (event, published)), None)
    return Publication(event, published, valid.median(), valid.max(), int((valid < pd.Timedelta(0)).sum()),
                       order.index.to_numpy()[: int((order > pd.Timedelta(0)).sum())][:2_000], entity)

