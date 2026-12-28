"""Plain pandas code for the steps that qde does with its own helpers.

Each function looks at the column and writes only the lines that this column needs, so
the exported script stays short enough to explain line by line. Values from the data only
ever appear as quoted literals.
"""

from __future__ import annotations

import re

import pandas as pd

from .parsing import (
    _DATE_FAMILIES, _FALSE, _TRUE, NULL_TOKENS, SOFT_NULL_TOKENS, infer_text_type, is_text, numeric_date_kind, parse_datetime,
    parse_numeric, unique_values,
)

_EXACT = {  # formats that pandas can read with one explicit pattern
    "YYYY-MM-DD": (r"\d{4}-\d{2}-\d{2}", "%Y-%m-%d"), "YYYY/MM/DD": (r"\d{4}/\d{2}/\d{2}", "%Y/%m/%d"),
    "YYYY.MM.DD": (r"\d{4}\.\d{2}\.\d{2}", "%Y.%m.%d"), "DD.MM.YYYY": (r"\d{2}\.\d{2}\.\d{4}", "%d.%m.%Y"),
    "YYYYMMDD": (r"\d{8}", "%Y%m%d"), "YYYY-MM": (r"\d{4}-\d{2}", "%Y-%m"), "Mon-YYYY": (r"[A-Za-z]{3}-\d{4}", "%b-%Y"),
    "a/b/YYYY": (r"\d{2}/\d{2}/\d{4}", "%d/%m/%Y"), "a-b-YYYY": (r"\d{2}-\d{2}-\d{4}", "%d-%m-%Y"),
}
_STARTS = {
    "YYYY-MM-DD": r"^\d{4}-\d{1,2}-", "YYYY/MM/DD": r"^\d{4}/", "YYYY.MM.DD": r"^\d{4}\.", "a/b/YYYY": r"^\d{1,2}/", "a-b-YYYY": r"^\d{1,2}-\d",
    "DD.MM.YYYY": r"^\d{1,2}\.\d", "DD Mon YYYY": r"^\d{1,2}[ -][A-Za-z]", "Mon DD, YYYY": r"^[A-Za-z]",
}


def _text(col: str, s: pd.Series, frame: str = "df") -> str:
    plain = pd.api.types.infer_dtype(s, skipna=True) in ("string", "empty")
    return f"{frame}[{col!r}].str.strip()" if plain else f"{frame}[{col!r}].astype('string').str.strip()"


def _rejected(uniques: pd.Series, parsed: pd.Series) -> list[str]:
    """Texts that qde refuses to read, and that pandas might read differently."""
    text = uniques.astype(str).str.strip()
    nulls = text.str.lower().isin(NULL_TOKENS | SOFT_NULL_TOKENS)
    return text[parsed.isna().to_numpy() & ~nulls.to_numpy()].tolist()


def dates(s: pd.Series, dayfirst: bool | None = None, target: str | None = None, frame: str = "df") -> str:
    """Code that turns a column into ``datetime64[ns]``. ``target`` is what the result is assigned to."""
    col = str(s.name)
    target = target or f"df[{col!r}]"
    ref, end = f"{frame}[{col!r}]", ".astype('datetime64[ns]')"
    if pd.api.types.is_datetime64_any_dtype(s):
        zone = ".dt.tz_convert('UTC').dt.tz_localize(None)" if getattr(s.dt, "tz", None) is not None else ""
        return f"{target} = {ref}{zone}{end}"
    if not is_text(s) and not isinstance(s.dtype, pd.CategoricalDtype):
        kind = numeric_date_kind(s, col)
        if kind == "YYYYMMDD":
            return f"{target} = pd.to_datetime({ref}.astype('Int64').astype('string'), format='%Y%m%d', errors='coerce'){end}"
        origin = ", origin='1899-12-30'" if kind == "excel" else ""
        return f"{target} = pd.to_datetime({ref}, unit={'D' if kind == 'excel' else kind!r}, errors='coerce'{origin}){end}"

    if isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype(object)
    uniques = unique_values(s)
    parsed = parse_datetime(s, dayfirst=dayfirst)
    first = bool(parsed.dayfirst)
    text = uniques.astype(str).str.strip()
    refused = _rejected(uniques, parse_datetime(uniques, dayfirst=first if parsed.dayfirst is not None else None).values)
    lines = [f"text = {_text(col, s, frame)}"]
    if refused:
        lines.append(f"text = text.where(~text.isin({refused!r}))  # not valid dates")
    if text.str.contains(r"\bsept\b", case=False).any():
        lines.append(r"text = text.str.replace(r'(?i)\bsept\b', 'Sep', regex=True)")
    parts = []
    for label in parsed.formats:
        pattern = dict(_DATE_FAMILIES)[label]
        mine = text[text.str.match(pattern)]
        only = "text" if len(parsed.formats) == 1 else f"text.where(text.str.contains(r'{_STARTS.get(label, '')}'))"
        if label == "YYYYQn":
            only = "text" if len(parsed.formats) == 1 else r"text.where(text.str.contains('Q'))"
            parts.append(f"pd.Series(pd.PeriodIndex({only}.str.replace(r'[- ]', '', regex=True), freq='Q').to_timestamp(), index=df.index)")
            continue
        exact = _EXACT.get(label)
        if label == "Mon-YYYY" and not mine.str.fullmatch(exact[0]).all():
            short = r"text.str.replace(r'(?i)^([a-z]{3})[a-z]*\.?[- /]', r'\1-', regex=True)"
            parts.append(f"pd.to_datetime({short}, format='%b-%Y', errors='coerce')")
            continue
        if exact and mine.str.fullmatch(exact[0]).all():
            order = exact[1] if first or not label.startswith("a") else exact[1].replace("%d", "%_").replace("%m", "%d").replace("%_", "%m")
            parts.append(f"pd.to_datetime(text, format={order!r}, errors='coerce')")
        else:
            day = ", dayfirst=True" if label == "DD.MM.YYYY" or (label.startswith("a") and first) else ""
            parts.append(f"pd.to_datetime({only}, format='mixed'{day}, errors='coerce', utc=True).dt.tz_localize(None)")
    if not parts:
        parts = ["pd.to_datetime(text, errors='coerce')"]
    if len(parts) == 1:
        lines.append(f"{target} = {parts[0]}{end}")
    else:
        lines.append(f"{target} = {parts[0]}{end}")
        lines += [f"{target} = {target}.fillna({p}{end})" for p in parts[1:]]
    return "\n".join(lines)


def _format_of(label: str, text: pd.Series, dayfirst: bool) -> str | None:
    """One strptime pattern for texts of one format, with their time of day; None if a single pattern cannot say it."""
    if label not in _EXACT or label == "YYYYMMDD" and not text.str.fullmatch(r"\d{8}").all():
        return None
    pattern = _EXACT[label][1]
    if label.startswith("a") and not dayfirst:
        pattern = pattern.replace("%d", "%_").replace("%m", "%d").replace("%_", "%m")
    if label.startswith("a") and text.str.contains(r"^\d+[/-]\d+[/-]\d{2}(?:\D|$)").all():
        pattern = pattern.replace("%Y", "%y")
    for sep in (" ", "T"):
        for tail, clock in ((r"\d{2}:\d{2}", "%H:%M"), (r"\d{2}:\d{2}:\d{2}", "%H:%M:%S"), (r"\d{2}:\d{2}:\d{2}\.\d+", "%H:%M:%S.%f")):
            if text.str.fullmatch(r"[^ T]+" + sep + tail).all():
                return f"{pattern}{sep}{clock}"
    return pattern


def _others(label: str, dayfirst: bool) -> list[str]:
    """Patterns worth trying when the format's usual one does not fit: month names and 12-hour clocks."""
    if "Mon" in label and label != "Mon-YYYY":
        days = [f"%d{sep}{month}{sep}{year}" for sep in "- /" for month in ("%b", "%B") for year in ("%Y", "%y")]
        return [*days, "%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%B %d %Y"]
    if label.startswith("a"):
        sep = "-" if "-" in label else "/"
        day = sep.join(["%d", "%m"] if dayfirst else ["%m", "%d"])
        return [f"{day}{sep}{year} {clock}" for year in ("%Y", "%y") for clock in ("%I:%M:%S %p", "%I:%M %p")]
    return []


def to_datetime_call(s: pd.Series, dayfirst: bool | None = None) -> str:
    """The ``pd.to_datetime`` line for one text column, checked against qde's own reading.

    Falls back to the longer code of :func:`dates` when one format is not enough.
    """
    col = str(s.name)
    parsed = parse_datetime(s, dayfirst=dayfirst)
    uniques = unique_values(s)
    raw = uniques.astype(str)
    text = raw.str.strip()
    good = parse_datetime(uniques, dayfirst=parsed.dayfirst).values.reset_index(drop=True)
    if len(parsed.formats) == 1 and good.notna().any():
        label = next(iter(parsed.formats))
        valid = text[good.notna().to_numpy()]
        for pattern in dict.fromkeys(filter(None, [_format_of(label, valid, bool(parsed.dayfirst)), *_others(label, bool(parsed.dayfirst))])):
            if pd.to_datetime(valid.head(50), format=pattern, errors="coerce").isna().any():
                continue
            read = pd.to_datetime(text, format=pattern, errors="coerce").reset_index(drop=True)
            if getattr(read.dt, "tz", None) is None and read.astype("datetime64[ns]").equals(good.astype("datetime64[ns]")):
                strip = ".str.strip()" if (raw != text).any() else ""
                coerce = "" if good.notna().all() else ", errors='coerce'"
                return f"df[{col!r}] = pd.to_datetime(df[{col!r}]{strip}, format={pattern!r}{coerce})"
    return dates(s, dayfirst)


def numbers(s: pd.Series, result: pd.Series) -> str:
    """Code that turns text into numbers, with only the replacements this column needs."""
    col = str(s.name)
    ref = f"df[{col!r}]"
    uniques = unique_values(s)
    text = uniques.astype(str).str.strip()
    p = parse_numeric(s)
    lines = [f"text = {_text(col, s)}"]
    refused = _rejected(uniques, parse_numeric(uniques).values)
    if refused:
        lines.append(f"text = text.where(~text.isin({refused!r}))  # not numbers")
    used = [c for c in "$€£¥%'\u00a0" if text.str.contains(c, regex=False).any()]
    if text.str.contains(r"\s", regex=True).any():
        used.append(" ")
    if used:
        lines.append(f"text = text.str.replace({'[' + ''.join(used).replace(' ', chr(92) + 's') + ']'!r}, '', regex=True)")
    if text.str.match(r"^\(.*\)$").any():
        lines.append(r"text = text.str.replace(r'^\((.*)\)$', r'-\1', regex=True)  # (5) means -5")
    if p.decimal_comma:
        lines.append("text = text.str.replace('.', '', regex=False).str.replace(',', '.', regex=False)  # 1.234,5 means 1234.5")
    elif text.str.contains(",", regex=False).any():
        lines.append("text = text.str.replace(',', '', regex=False)  # thousands separator")
    end = " / 100" if p.percent == "all" else ""
    kind = str(result.dtype)
    lines.append(f"{ref} = pd.to_numeric(text, errors='coerce').astype('float64'){end}")
    if kind != "float64":
        lines.append(f"{ref} = {ref}.astype({kind!r})")
    return "\n".join(lines)


def booleans(s: pd.Series, result: pd.Series) -> str:
    col = str(s.name)
    words = unique_values(s).astype(str).str.strip().str.lower()
    mapping = {w: w in _TRUE for w in words.unique() if w in _TRUE | _FALSE}
    text = _text(col, s)
    return f"df[{col!r}] = {text}.str.lower().map({mapping!r}).astype({str(result.dtype)!r})"


def tidy_text(s: pd.Series, mapping: dict[str, str] | None = None) -> str:
    """Trim and collapse spaces, blank to missing, and unify spellings."""
    col = str(s.name)
    ref = f"df[{col!r}]"
    words = [u for u in s.dropna().unique() if isinstance(u, str)]
    if pd.api.types.infer_dtype(s, skipna=True) != "string":  # numbers among the text: change only the text
        swap = {}
        for w in words:
            new = re.sub(r"\s+", " ", w.strip())
            new = (mapping or {}).get(new, new)
            if new != w:
                swap[w] = new
        blank = [k for k, v in swap.items() if v == ""]
        lines = [f"{ref} = {ref}.replace({ {k: v for k, v in swap.items() if v != ''}!r})"]
        return "\n".join(lines + ([f"{ref} = {ref}.mask({ref}.isin({blank!r}))"] if blank else []))
    lines = []
    if any(w != w.strip() for w in words) or "" in words:
        lines.append(f"{ref} = {ref}.str.strip()")
    if any(re.search(r"\s\s|[^\S ]", w.strip()) for w in words):
        odd = "\u00a0" if any("\u00a0" in w for w in words) else ""
        lines.append(f"{ref} = {ref}.str.replace({'[' + chr(92) + 's' + odd + ']+'!r}, ' ', regex=True)")
    if any(not w.strip() for w in words):
        lines.append(f"{ref} = {ref}.mask({ref} == '')  # blank means missing")
    if mapping:
        lines.append(f"{ref} = {ref}.replace({mapping!r})")
    return "\n".join(lines) or f"{ref} = {ref}"


def ordered(df: pd.DataFrame, order: str | None) -> tuple[str, str]:
    """(lines to run first, expression) for the rows in the order of a column."""
    if not order:
        return "", "df"
    if is_text(df[order]) and infer_text_type(df[order]) == "datetime":
        return dates(df[order], target="when") + "\n", "df.loc[when.sort_values(kind='stable').index]"
    return "", f"df.sort_values({order!r}, kind='stable')"


def sorting(df: pd.DataFrame, cols: list[str], ascending: bool | list[bool]) -> str:
    dated = [c for c in cols if is_text(df[c]) and infer_text_type(df[c]) == "datetime"]
    if not dated:
        return f"df = df.sort_values({cols!r}, ascending={ascending!r}, kind='stable')"
    lines = [f"keys = df[{cols!r}].copy()"]
    lines += [dates(df[c], target=f"keys[{c!r}]") for c in dated]
    return "\n".join([*lines, f"df = df.loc[keys.sort_values({cols!r}, ascending={ascending!r}, kind='stable').index]"])


def fences(s: pd.Series, by: str | None, k: float) -> str:
    """Lines that define ``values``, ``low``, ``high`` and ``mask`` for an outlier step."""
    col = str(s.name)
    inf = ".replace([np.inf, -np.inf], np.nan)" if pd.api.types.is_float_dtype(s) and s.isin([float("inf"), float("-inf")]).any() else ""
    lines = [f"values = df[{col!r}].astype('float64')", f"clean = values{inf}" if inf else ""]
    name = "clean" if inf else "values"
    if by:
        groups = f"{name}.groupby(df[{by!r}], observed=True)"
        lines += [f"q1 = {groups}.transform(lambda x: x.quantile(0.25))", f"q3 = {groups}.transform(lambda x: x.quantile(0.75))"]
    else:
        lines += [f"q1, q3 = {name}.quantile(0.25), {name}.quantile(0.75)"]
    lines += [f"low, high = q1 - {k} * (q3 - q1), q3 + {k} * (q3 - q1)", "mask = ((values < low) | (values > high)) & (high > low)"]
    return "\n".join(ln for ln in lines if ln)
