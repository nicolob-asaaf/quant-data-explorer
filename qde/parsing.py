"""Parse text into numbers, dates and booleans, and report how reliable it was.

Every parser works on the *unique* values of a column and maps the result back,
which keeps it fast on long columns.  Nothing here guesses silently: ambiguous
dates such as 03/04/2024 are flagged rather than converted.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

#: Tokens that always mean "missing" when they fill a whole cell.
NULL_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "#n/a", "nan", "null", "<na>", "nat"}
)
#: Tokens that usually mean "missing" but deserve a human decision in text columns.
SOFT_NULL_TOKENS: frozenset[str] = frozenset(
    {"none", "nil", "-", "--", "?", ".", "missing", "unknown", "not available", "tbd", "#value!", "#ref!", "#div/0!"}
)
_TRUE = {"true", "yes", "y", "t"}
_FALSE = {"false", "no", "n", "f"}

ID_TOKENS = {"id", "ids", "uuid", "guid", "key", "isin", "cusip", "sedol", "figi", "code", "ref"}
ENTITY_TOKENS = {
    "ticker", "symbol", "sym", "isin", "cusip", "sedol", "figi", "ric", "instrument", "asset",
    "security", "stock", "contract", "pair", "entity", "sensor", "device", "station", "store",
    "account", "customer", "client", "user", "product", "sku", "country", "city", "region", "zone", "node", "hub", "name",
}
TIME_TOKENS = {
    "date", "datetime", "time", "timestamp", "ts", "day", "dt", "asof", "expiry", "maturity", "month",
    "at", "epoch",
}


def is_text(s: pd.Series) -> bool:
    """True for object and string columns (pandas 2 and 3)."""
    return s.dtype == object or isinstance(s.dtype, pd.StringDtype)


def name_tokens(name: object) -> set[str]:
    """Split a column name into lower-case words: ``tradeDate_utc`` -> {trade, date, utc}."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t}


def is_id_name(name: object) -> bool:
    return bool(name_tokens(name) & ID_TOKENS)


def is_identifier(s: pd.Series, name: object) -> bool:
    """A number that labels something: named like an id and always whole, even if gaps made it a float."""
    if not is_id_name(name):
        return False
    if pd.api.types.is_float_dtype(s):
        v = s.dropna()
        return len(v) > 0 and bool((v == v.round()).all())
    return True


def is_row_number(s: pd.Series) -> bool:
    """Whole numbers that go up by one on every row: a saved index or a running number."""
    if not pd.api.types.is_integer_dtype(s) or len(s) < 5 or s.isna().any():
        return False
    v = s.to_numpy(dtype="int64")
    return bool(v[-1] - v[0] == len(v) - 1 and (np.diff(v) == 1).all())


def is_saved_index(s: pd.Series, name: object) -> bool:
    """An unnamed whole-number column that only ever goes up: row labels written to the file."""
    if not (str(name).startswith("Unnamed") or name_tokens(name) == {"index"}) or not pd.api.types.is_integer_dtype(s):
        return False
    return len(s) > 1 and not s.isna().any() and bool(s.is_monotonic_increasing and s.is_unique)


def holds_lists(s: pd.Series) -> bool:
    """Text cells that hold several values, such as '27,38,20'."""
    v = s.dropna().head(2_000)
    return is_text(s) and len(v) > 0 and bool(v.astype(str).str.contains(r"[,;|]").mean() > 0.2)


def is_null_token(value: object, soft: bool = True) -> bool:
    if not isinstance(value, str):
        return False
    v = value.strip().lower()
    return v in NULL_TOKENS or (soft and v in SOFT_NULL_TOKENS)


def unique_values(s: pd.Series) -> pd.Series:
    """Unique non-null values. Falls back to strings for unhashable objects."""
    s = s.dropna()
    try:
        return pd.Series(s.unique())
    except TypeError:
        return pd.Series(s.astype(str).unique())


def safe_nunique(s: pd.Series) -> int:
    try:
        return int(s.nunique())
    except TypeError:
        return int(s.astype(str).nunique())


def _map_back(s: pd.Series, uniques: pd.Series, parsed: pd.Series) -> pd.Series:
    """Broadcast values parsed for ``uniques`` back on to the full column."""
    codes = pd.Index(uniques).get_indexer(pd.Index(s))
    out = parsed.reset_index(drop=True).reindex(codes)  # -1 (missing) -> NaN / NaT
    out.index = s.index
    out.name = s.name
    return out


# --------------------------------------------------------------------------- numbers
_NUM_CLEAN = re.compile(r"[\s\u00a0'$€£¥%]")
_US = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d*)?(?:[eE][+-]?\d+)?$")
_EU = re.compile(r"^[+-]?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?$")
_EU_DECIMAL = re.compile(r"^[+-]?(?:\d{1,3}(?:\.\d{3})+,\d+|\d+,(?:\d{1,2}|\d{4,})|0,\d+)$")
_US_DECIMAL = re.compile(r"\d,\d{3}\.\d|^[+-]?\d*\.(?:\d{1,2}|\d{4,})$|^[+-]?0?\.\d+$")


@dataclass
class NumberParse:
    """Result of parsing text as numbers."""

    values: pd.Series
    failed: list[str] = field(default_factory=list)
    n_failed: int = 0
    n_ok: int = 0
    decimal_comma: bool = False
    percent: str = "none"  # none | all | mixed
    leading_zeros: bool = False

    @property
    def rate(self) -> float:
        total = self.n_ok + self.n_failed
        return self.n_ok / total if total else 0.0

    @property
    def clean(self) -> bool:
        """Every value parsed and there is only one sensible reading."""
        return self.n_ok > 0 and self.n_failed == 0 and self.percent != "mixed" and not self.leading_zeros


def parse_numeric(s: pd.Series) -> NumberParse:
    """Parse text numbers: currency, thousands separators, percent, (1.5) negatives, 1.234,5."""
    uniq = unique_values(s)
    text = uniq.astype(str).str.strip()
    nulls = text.str.lower().isin(NULL_TOKENS | SOFT_NULL_TOKENS)
    is_pct = text.str.endswith("%") & ~nulls
    paren = text.str.match(r"^\(.*\)$")
    core = text.str.replace(_NUM_CLEAN, "", regex=True)
    core = core.where(~paren, "-" + core.str.strip("()"))
    grouped_eu = core.str.match(r"^[+-]?\d{1,3}(?:\.\d{3}){2,}$").any()  # 1.234.567 can only be a European integer
    has_eu, has_us = core.str.match(_EU_DECIMAL).any(), core.str.contains(_US_DECIMAL).any()
    comma = bool((has_eu or grouped_eu) and not has_us)
    ok = core.str.match(_EU if comma else _US) & core.str.contains(r"\d")
    if comma:
        core = core.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        core = core.str.replace(",", "", regex=False)
    parsed = pd.to_numeric(core.where(ok & ~nulls), errors="coerce").astype("float64")

    ok_pct = is_pct & parsed.notna()
    percent = "none" if not ok_pct.any() else ("all" if (is_pct | nulls).all() else "mixed")
    if percent == "all":
        parsed = parsed / 100

    values = _map_back(s, uniq, parsed)
    bad = parsed.isna() & ~nulls
    n_failed = int(_map_back(s, uniq, bad.astype(float)).eq(1).sum())
    zeros = bool(text.str.match(r"^0\d+$").any())
    finite = values.dropna()
    if len(finite) and percent == "none" and (finite == finite.round()).all() and finite.abs().max() < 2**53:
        if not text.str.contains(r"[.,]\d{1,2}$", regex=True).any():
            values = values.astype("int64") if values.notna().all() else values.astype("Int64")
    return NumberParse(values, text[bad].head(5).tolist(), n_failed, int(finite.size), comma, percent, zeros)


# --------------------------------------------------------------------------- dates
_TIME = r"(?:[T ]\s*\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?\s*(?:[AaPp][Mm])?\s*(?:Z|UTC|[+-]\d{2}:?\d{2})?)?$"
_MON = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?"
        r"|nov(?:ember)?|dec(?:ember)?)\.?")
_DATE_FAMILIES: list[tuple[str, re.Pattern[str]]] = [
    ("YYYY-MM-DD", re.compile(r"^\d{4}-\d{1,2}-\d{1,2}" + _TIME)),
    ("YYYY/MM/DD", re.compile(r"^\d{4}/\d{1,2}/\d{1,2}" + _TIME)),
    ("YYYY.MM.DD", re.compile(r"^\d{4}\.\d{1,2}\.\d{1,2}" + _TIME)),
    ("a/b/YYYY", re.compile(r"^\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})" + _TIME)),
    ("a-b-YYYY", re.compile(r"^\d{1,2}-\d{1,2}-(?:\d{4}|\d{2})" + _TIME)),
    ("DD.MM.YYYY", re.compile(r"^\d{1,2}\.\d{1,2}\.\d{4}" + _TIME)),
    ("YYYYMMDD", re.compile(r"^(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])$")),
    ("YYYY-MM", re.compile(r"^(?:19|20)\d{2}-(?:0[1-9]|1[0-2])$")),
    ("YYYYQn", re.compile(r"^(?:19|20)\d{2}[- ]?Q[1-4]$")),
    ("Mon-YYYY", re.compile(r"^" + _MON + r"[- /](?:19|20)\d{2}$", re.I)),
    ("DD Mon YYYY", re.compile(r"^\d{1,2}[ -]" + _MON + r"[ ,-]+\d{2,4}" + _TIME, re.I)),
    ("Mon DD, YYYY", re.compile(r"^" + _MON + r" \d{1,2},? \d{4}" + _TIME, re.I)),
]
_AB = ("a/b/YYYY", "a-b-YYYY")


@dataclass
class DateParse:
    """Result of parsing text as dates."""

    values: pd.Series
    formats: dict[str, int] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)
    n_failed: int = 0
    n_ok: int = 0
    ambiguous: bool = False  # day/month order cannot be determined from the data
    conflict: bool = False  # some rows can only be day-first, others only month-first
    dayfirst: bool | None = None
    examples: list[str] = field(default_factory=list)  # one value per format

    @property
    def rate(self) -> float:
        total = self.n_ok + self.n_failed
        return self.n_ok / total if total else 0.0

    @property
    def clean(self) -> bool:
        return self.n_ok > 0 and self.n_failed == 0 and not self.ambiguous and not self.conflict


def _to_dt(values: pd.Series, **kwargs: object) -> pd.Series:
    out = pd.to_datetime(values, errors="coerce", utc=True, **kwargs)  # type: ignore[call-overload]
    return out.dt.tz_localize(None).astype("datetime64[ns]")


_RECENT: dict[tuple, DateParse] = {}  # the last few long columns, because each check needs the same dates


def parse_datetime(s: pd.Series, dayfirst: bool | None = None) -> DateParse:
    """Parse text dates; see :func:`_parse_datetime`. Long columns are remembered by their content."""
    if len(s) < 50_000:
        return _parse_datetime(s, dayfirst)
    try:
        codes = pd.util.hash_pandas_object(s, index=False).to_numpy()
    except TypeError:
        return _parse_datetime(s, dayfirst)
    key = (len(s), str(s.dtype), dayfirst, hashlib.sha256(codes.tobytes()).digest())
    if key not in _RECENT:
        result = _parse_datetime(s, dayfirst)
        while len(_RECENT) >= 4:
            _RECENT.pop(next(iter(_RECENT)))
        _RECENT[key] = result
    values = _RECENT[key].values.copy()
    values.index, values.name = s.index, s.name
    return replace(_RECENT[key], values=values)


def _parse_datetime(s: pd.Series, dayfirst: bool | None = None) -> DateParse:
    """Parse text dates, one format family at a time.

    ``dayfirst=None`` infers the order from values such as 25/03/2024.  Time-zone
    offsets are converted to UTC and the zone is then dropped.
    """
    uniq = unique_values(s)
    text = uniq.astype(str).str.strip()
    nulls = text.str.lower().isin(NULL_TOKENS | SOFT_NULL_TOKENS)
    parsed = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
    family = pd.Series("", index=text.index, dtype=object)
    for label, pattern in _DATE_FAMILIES:
        family[(family == "") & text.str.match(pattern)] = label

    ambiguous = conflict = False
    ab = family.isin(_AB)
    if ab.any():
        parts = text[ab].str.extract(r"^(\d{1,2})[/-](\d{1,2})").astype(int)
        day_first, month_first = bool((parts[0] > 12).any()), bool((parts[1] > 12).any())
        conflict = day_first and month_first
        if dayfirst is None:
            ambiguous = not day_first and not month_first and not (parts[0] == parts[1]).all()
            dayfirst = day_first and not month_first
        else:
            ambiguous = conflict = False
    for label in [f for f in family.unique() if f]:
        mask = family == label
        chunk = text[mask]
        if label == "YYYYMMDD":
            parsed[mask] = _to_dt(chunk, format="%Y%m%d")
        elif label == "YYYY-MM":
            parsed[mask] = _to_dt(chunk, format="%Y-%m")
        elif label == "Mon-YYYY":
            parsed[mask] = _to_dt(chunk.str.replace(r"^([A-Za-z]{3})[a-z]*\.?[- /]", r"\1-", regex=True, case=False), format="%b-%Y")
        elif label == "YYYYQn":
            quarters = pd.PeriodIndex(chunk.str.replace(r"[- ]", "", regex=True), freq="Q")
            parsed[mask] = pd.Series(quarters.to_timestamp(), index=chunk.index).astype("datetime64[ns]")
        else:
            use_dayfirst = label == "DD.MM.YYYY" or (label in _AB and bool(dayfirst))
            fixed = chunk.str.replace(r"\bsept\b", "Sep", regex=True, case=False)
            parsed[mask] = _to_dt(fixed, format="mixed", dayfirst=use_dayfirst)

    bad = parsed.isna() & ~nulls
    counts_src = _map_back(s, uniq, family.where(~nulls, "")).dropna()
    formats = {str(k): int(v) for k, v in counts_src[counts_src != ""].value_counts().items()}
    n_failed = int(_map_back(s, uniq, bad.astype(float)).eq(1).sum())
    values = _map_back(s, uniq, parsed)
    return DateParse(values, formats, text[bad].head(5).tolist(), n_failed, int(values.notna().sum()),
                     ambiguous, conflict, dayfirst if ab.any() else None,
                     [text[family == f].iloc[0] for f in formats])


# --------------------------------------------------------------------------- booleans
def parse_boolean(s: pd.Series) -> pd.Series | None:
    """Return a boolean column when the values are exactly a true/false vocabulary, else None."""
    uniq = unique_values(s)
    if uniq.empty or len(uniq) > 12:
        return None
    text = uniq.astype(str).str.strip().str.lower()
    keep = ~text.isin(NULL_TOKENS)
    vocab = set(text[keep])
    if not vocab or not vocab <= (_TRUE | _FALSE) or not (vocab & _TRUE and vocab & _FALSE):
        return None
    mapping = {u: (t in _TRUE) for u, t, k in zip(uniq, text, keep) if k}
    out = s.map(mapping)
    return out.astype(bool) if out.notna().all() else out.astype("boolean")


# --------------------------------------------------------------------------- numeric timestamps
def numeric_date_kind(s: pd.Series, name: object = "") -> str | None:
    """Recognise integers that are really dates: 'YYYYMMDD', 'excel' day numbers, or epoch 's' / 'ms' / 'us' / 'ns'."""
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return None
    v = s.dropna()
    if v.empty:
        return None
    hinted = bool(name_tokens(name) & TIME_TOKENS)
    if not hinted and not 19000101 <= float(v.iloc[0]) <= 21001231:
        return None
    if len(v) > 20_000:
        v = v.sample(20_000, random_state=0)
    v = v.astype("float64")
    if not np.isfinite(v).all() or (v != v.round()).any():
        return None
    lo, hi = float(v.min()), float(v.max())
    if 19000101 <= lo and hi <= 21001231:
        month, day = (v // 100) % 100, v % 100
        if month.between(1, 12).all() and day.between(1, 31).all() and (hinted or v.nunique() > 30):
            return "YYYYMMDD"
    if name_tokens(name) & {"date", "day", "dt", "asof", "expiry", "maturity"} and 20_000 <= lo and hi <= 60_000:
        return "excel"  # days since 1899-12-30: 1954 .. 2064
    if hinted:
        for unit, scale in (("s", 1), ("ms", 1e3), ("us", 1e6), ("ns", 1e9)):
            if 3e8 * scale <= lo and hi <= 4.2e9 * scale:  # 1979 .. 2103
                return unit
    return None


def as_datetime(s: pd.Series, dayfirst: bool | None = None) -> pd.Series:
    """Best-effort conversion of any date-like column to naive ``datetime64[ns]``."""
    if pd.api.types.is_datetime64_any_dtype(s):
        if getattr(s.dt, "tz", None) is not None:
            s = s.dt.tz_convert("UTC").dt.tz_localize(None)
        return s.astype("datetime64[ns]")
    if isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype(object)
    if is_text(s):
        return parse_datetime(s, dayfirst=dayfirst).values
    kind = numeric_date_kind(s, s.name)
    if kind == "YYYYMMDD":
        return _to_dt(s.astype("Int64").astype("string"), format="%Y%m%d")
    if kind == "excel":
        return _to_dt(s, unit="D", origin="1899-12-30")
    if kind:
        return _to_dt(s, unit=kind)
    return pd.Series(pd.NaT, index=s.index, name=s.name, dtype="datetime64[ns]")


def time_key(s: pd.Series) -> pd.Series:
    """Sort key: dates stored as text sort chronologically, anything else as it is."""
    if is_text(s) and infer_text_type(s) == "datetime":
        return as_datetime(s)
    return s


def infer_text_type(s: pd.Series, sample: int = 5_000, threshold: float = 0.8) -> str | None:
    """What a text column really holds: 'boolean', 'numeric', 'datetime' or None (genuine text)."""
    v = s.dropna()
    if v.empty:
        return None
    if len(v) > sample:
        v = v.sample(sample, random_state=0)
    if parse_boolean(v) is not None:
        return "boolean"
    dates = parse_datetime(v)
    if dates.rate >= threshold:
        if set(dates.formats) == {"YYYYMMDD"} and not (name_tokens(s.name) & TIME_TOKENS):
            return "numeric"
        return "datetime"
    if parse_numeric(v).rate >= threshold:
        return "numeric"
    return None


PERIOD_TOKENS = {"day", "week", "month", "quarter", "year", "period", "session", "season", "round", "wave", "step", "hour"}


def is_period_number(s: pd.Series, name: object) -> bool:
    """Whole numbers that count days or other periods, such as date_id, day, week_number or year."""
    tokens = name_tokens(name)
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or tokens & {"of", "since", "until", "to", "per", "in"}:
        return False
    named = "date" in tokens or tokens & PERIOD_TOKENS and (len(tokens) == 1 or tokens & {"id", "idx", "index", "no", "nr", "num", "number", "settlement", "trading", "delivery"})
    if not named or safe_nunique(s) < (5 if tokens & {"year", "quarter", "season", "round", "wave", "period"} else 10):
        return False
    v = s.dropna()
    return not pd.api.types.is_float_dtype(s) or bool(np.isfinite(v).all() and (v == v.round()).all())
