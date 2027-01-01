"""Load CSV, Excel, Parquet, Feather and JSON files and report every assumption made on the way."""

from __future__ import annotations

import bz2
import csv
import gzip
import contextlib
import io
import json
import lzma
import re
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

TEXT_SUFFIXES = {".csv", ".tsv", ".txt", ".dat", ".data", ".psv", ""}
EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xls"}
PARQUET_SUFFIXES = {".parquet", ".pq"}
FEATHER_SUFFIXES = {".feather", ".arrow"}
JSON_SUFFIXES = {".json", ".jsonl", ".ndjson"}
PACKED_SUFFIXES = {".gz", ".zip", ".bz2", ".xz"}
SUPPORTED = sorted((TEXT_SUFFIXES | EXCEL_SUFFIXES | PARQUET_SUFFIXES | FEATHER_SUFFIXES | JSON_SUFFIXES | PACKED_SUFFIXES) - {""})
SPACES = r"\s+"
AUTO = "auto"


class LoadError(ValueError):
    """The file could not be read; the message is meant for the user."""


@dataclass
class LoadedTable:
    name: str
    df: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    plain: str = ""  # plain pandas code that gives the same table, with YOUR_FILE as path


def _read_bytes(source: str | Path | bytes | BinaryIO) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if not path.is_file():
            raise LoadError(f"No file at {path}")
        return path.read_bytes()
    source.seek(0)
    return source.read()


def nested_to_text(df: pd.DataFrame, notes: list[str] | None = None, code: list[str] | None = None) -> pd.DataFrame:
    """Store lists, dictionaries and arrays inside cells as text, because they cannot be compared or grouped."""
    nested = [c for c in df.columns if df[c].dtype == object
              and df[c].dropna().map(lambda v: isinstance(v, (list, dict, set, np.ndarray))).any()]
    if nested:
        df = df.assign(**{c: df[c].map(lambda v: v if v is None else str(v)) for c in nested})
        if notes is not None:
            notes.append(f"Nested values were turned into text: {', '.join(nested)}.")
        if code is not None:
            code += [f"df[{c!r}] = df[{c!r}].map(lambda v: v if v is None else str(v))  # lists become text" for c in nested]
    return df


def _tidy(df: pd.DataFrame, notes: list[str], code: list[str] | None = None) -> pd.DataFrame:
    """Plain row numbers as index, and unique text column names. ``code`` collects the same steps as pandas code."""
    code = [] if code is None else code
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(str(p) for p in c if str(p)) for c in df.columns]
        notes.append("Multi-level column headers were joined with underscores.")
    if not (isinstance(df.index, pd.RangeIndex) and df.index.start == 0 and df.index.step == 1):
        if any(n is not None for n in df.index.names):
            notes.append(f"The stored index {[n for n in df.index.names]} was turned into regular columns.")
            taken = [n for n in df.index.names if n in df.columns]
            df = df.reset_index(drop=bool(taken))
            code.append(f"df = df.reset_index({'drop=True' if taken else ''})")
        else:
            df = df.reset_index(drop=True)
            code.append("df = df.reset_index(drop=True)")
    names, seen = [], set()
    for col in map(str, df.columns):
        new, i = col, 1
        while new in seen:
            new, i = f"{col}.{i}", i + 1
        seen.add(new)
        names.append(new)
    if names != list(df.columns):
        code.append(f"df.columns = {names!r}")
    df.columns = names
    return nested_to_text(df, notes, code)


def _decode(raw: bytes) -> tuple[str, str]:
    """Encoding name and a decoded head of the file."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "utf-16", raw[:200_000 - 200_000 % 2].decode("utf-16", errors="replace")
    try:
        raw.decode("utf-8")
        return "utf-8-sig", raw[:200_000].decode("utf-8-sig", errors="replace")
    except UnicodeDecodeError:
        return "cp1252", raw[:200_000].decode("cp1252", errors="replace")


def sniff_delimiter(head: str) -> str:
    """Pick the delimiter that splits the first lines most consistently."""
    lines = [ln for ln in head.splitlines()[:50] if ln.strip()]
    if head and not head.endswith("\n") and len(lines) > 2:
        lines = lines[:-1]
    best, best_score = ",", 0.0
    for delim in (",", ";", "\t", "|"):
        try:
            widths = [len(r) for r in csv.reader(lines, delimiter=delim)]
        except csv.Error:
            continue
        if not widths:
            continue
        mode = max(set(widths), key=widths.count)
        if mode > 1 and widths.count(mode) >= 0.3 * len(widths):
            score = widths.count(mode) / len(widths) + min(mode, 50) / 1000
            if score > best_score:
                best, best_score = delim, score
    if best_score < 0.9:  # columns lined up with spaces
        widths = [len(ln.split()) for ln in lines]
        mode = max(set(widths), key=widths.count) if widths else 0
        cells = [c for ln in lines[1:] for c in ln.split()]
        if mode > 1 and len(lines) > 2 and widths.count(mode) >= 0.9 * len(widths) and sum(map(_is_value, cells)) >= 0.3 * len(cells):
            return SPACES
    return best


def _split(lines: list[str], delimiter: str) -> list[list[str]]:
    if delimiter == SPACES:
        return [ln.split() for ln in lines]
    return list(csv.reader(lines, delimiter=delimiter))


def _is_value(cell: str) -> bool:
    """A cell that reads as data (a number, date or time) rather than as a column name."""
    from .parsing import _DATE_FAMILIES

    cell = cell.strip()
    if re.fullmatch(r"[-+(]?[$€£]?\d[\d,.]*(?:[eE][-+]?\d+)?[%)]?|[-+]?\.\d+", cell):
        return True
    return any(p.match(cell) for _, p in _DATE_FAMILIES) or bool(re.fullmatch(r"\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?", cell))


def find_header(rows: list[list[str]]) -> tuple[int, bool]:
    """(index of the first table row, whether that row holds names).

    Skips titles above the table: lines with fewer fields than the table has. The first
    row counts as data only when its cells look like the values below them.
    """
    widths = [len(r) for r in rows if len(r) > 1]
    if not widths:
        return 0, True
    width = max(set(widths), key=widths.count)
    start = next(i for i, r in enumerate(rows) if len(r) >= width - 1 and len(r) > 1 and (len(r) == width or _next_width(rows, i) == width))
    first, below = rows[start], [r for r in rows[start + 1:] if len(r) == width]
    if len(first) != width or len(below) < 2:
        return start, True
    if any(not c.strip() for c in first) or len(set(first)) < len(first) and not all(map(_is_value, first)):
        return start, True  # an unnamed index column, or repeated names
    matches = values = 0
    for k, cell in enumerate(first):
        column = [r[k] for r in below if r[k].strip()]
        if column and sum(map(_is_value, column)) >= 0.8 * len(column):
            values += 1
            matches += _is_value(cell)
    if not values or matches < values:
        return start, True
    # Dates or strikes across the top, as in a pivot table, run in sequence; data does not.
    numbers = pd.to_numeric(pd.Series(first), errors="coerce").dropna()
    if len(numbers) == width >= 4 and (numbers.diff().dropna() == numbers.diff().iloc[1]).all():
        return start, True
    return start, False


def _next_width(rows: list[list[str]], i: int) -> int:
    return len(rows[i + 1]) if i + 1 < len(rows) else 0


def read_text_table(raw: bytes, delimiter: str | None = None, header_row: int | str | None = AUTO,
                    code: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Read delimited text.

    ``header_row`` is the 0-based line that holds the column names, ``None`` for a file
    without names, or ``"auto"`` to skip titles and recognise files without names.
    """
    notes: list[str] = []
    if not raw.strip():
        raise LoadError("The file is empty.")
    encoding, head = _decode(raw)
    if "\x00" in head[:5_000]:
        raise LoadError("This is a binary file, not text. Convert it to CSV or Parquet first.")
    all_lines = head.splitlines()
    named = header_row is not None
    if header_row == AUTO:
        probe = all_lines[:60]
        delim = delimiter or sniff_delimiter("\n".join(probe) + "\n")
        position, named = find_header(_split(probe, delim))
        if position:
            notes.append(f"Skipped {position} line(s) above the table. Set header_row if that is wrong.")
        if not named:
            notes.append("WARNING: the first line looks like data, so the columns were named col_0, col_1, … "
                         "If it does hold names, load with header_row=0.")
    else:
        position = int(header_row or 0)
        delim = delimiter or sniff_delimiter("\n".join(all_lines[position:]) + "\n")
    if encoding != "utf-8-sig":
        notes.append(f"Read with {encoding} encoding because the file is not UTF-8.")
    if delim != ",":
        shown = "tabs" if delim == "\t" else "spaces" if delim == SPACES else repr(delim)
        notes.append(f"Fields are separated by {shown}.")
    kwargs: dict = {"sep": delim, "encoding": encoding, "header": 0 if named else None, "skiprows": position}

    # With more fields than names, pandas silently turns the first column into row labels.
    fields = _split([ln for ln in all_lines[position:position + 21] if ln.strip()], delim)
    header, body = (fields[0], fields[1:]) if fields and named else ([], [])
    shifted = bool(body) and all(len(r) > len(header) for r in body)
    if shifted and all(r[-1] == "" and len(r) == len(header) + 1 for r in body):
        kwargs["index_col"], shifted = False, False  # only a trailing separator
        warnings.filterwarnings("ignore", message="Length of header or names", category=pd.errors.ParserWarning)

    # Codes such as 00123 would lose their zeros if read as integers.
    keep_text: dict[str, type] = {}
    try:
        sample = pd.read_csv(io.BytesIO(raw), dtype=str, nrows=5_000, on_bad_lines="skip", **kwargs)
        for col in sample.columns if not shifted else []:
            values = sample[col].dropna()
            if len(values) and values.str.fullmatch(r"0\d+").any() and values.str.fullmatch(r"\d+").all():
                keep_text[col] = str
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        pass
    try:  # pandas reads these words as missing, although None or NA can be a real answer (or Namibia)
        words = pd.read_csv(io.BytesIO(raw), dtype=str, nrows=5_000, on_bad_lines="skip", keep_default_na=False, **kwargs)
        for word in ("None", "NA"):
            hit = {c: int((words[c] == word).sum()) for c in words.columns if (words[c] == word).any()} if not shifted else {}
            texty = [c for c in hit if not words[c][~words[c].isin(["", "None", "NA"])].head(50).map(_is_value).any()]
            if texty:
                shown = ", ".join(map(str, texty[:5])) + (" …" if len(texty) > 5 else "")
                notes.append(f"The word '{word}' was read as missing in {shown}. If it is a real category there, fill those cells with '{word}'.")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, TypeError):
        pass
    if keep_text:
        notes.append(f"Kept as text to preserve leading zeros: {', '.join(map(str, keep_text))}.")

    try:
        try:
            df = pd.read_csv(io.BytesIO(raw), low_memory=False, dtype=keep_text or None, **kwargs)
        except pd.errors.ParserError:
            with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(io.StringIO()) as printed:
                warnings.simplefilter("always")
                df = pd.read_csv(io.BytesIO(raw), low_memory=False, dtype=keep_text or None,
                                 on_bad_lines="warn", **kwargs)
            skipped = len(re.findall("Skipping line", " ".join([printed.getvalue(), *(str(w.message) for w in caught)])))  # pandas before 2.2 prints it
            kwargs["on_bad_lines"] = "skip"
            notes.append(f"WARNING: {skipped or 'Some'} malformed line(s) had too many fields and were skipped.")
    except pd.errors.EmptyDataError as exc:
        raise LoadError("The file has no columns to read.") from exc
    except (pd.errors.ParserError, UnicodeError, ValueError) as exc:
        raise LoadError(f"Could not parse the file: {exc}") from exc
    if shifted:
        notes.append("WARNING: rows have more fields than the header, so the extra leading field(s) "
                     "became 'unnamed_…' columns. Check that the names line up.")
        df.index.names = [f"unnamed_{i}" for i in range(df.index.nlevels)]
        df = df.reset_index()
        extra = f"df.index.names = {list(df.columns[:df.shape[1] - len(header)])!r}\ndf = df.reset_index()"
    else:
        extra = ""
    if code is not None:
        shown = {k: v for k, v in kwargs.items() if not (k == "sep" and v == "," or k == "header" and v == 0 or k == "skiprows" and not v
                                                         or k == "encoding" and v == "utf-8-sig" and raw[:3] != b"\xef\xbb\xbf")}
        options = "".join(f", {k}={v!r}" for k, v in shown.items())
        options += f", dtype={{{', '.join(f'{c!r}: str' for c in keep_text)}}}" if keep_text else ""
        code.append(f"df = pd.read_csv('YOUR_FILE'{options}, low_memory=False)")
        code += [extra] if extra else []
    if not named:
        df.columns = [f"col_{i}" for i in range(df.shape[1])]
        if code is not None:
            code.append(f"df.columns = {list(df.columns)!r}")
    seen: set[str] = set()
    repeated = sorted({h for h in header if h and (h in seen or seen.add(h))})  # type: ignore[func-returns-value]
    if repeated:
        more = f" and {len(repeated) - 5} more" if len(repeated) > 5 else ""
        notes.append(f"WARNING: repeated column names in the file ({', '.join(repeated[:5])}{more}); the copies got a .1, .2 suffix.")
    return df, notes


def read_json_table(raw: bytes, code: list[str] | None = None) -> pd.DataFrame:
    """Records, JSON lines, a dictionary of columns, or one object that wraps a list of records."""
    code = [] if code is None else code
    code += ["with open('YOUR_FILE', encoding='utf-8-sig') as f:", "    data = json.load(f)"]
    text = _decode(raw)[0]
    content = raw.decode(text)
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        try:
            data = [json.loads(ln) for ln in content.splitlines() if ln.strip()]
            code[-1] = "    data = [json.loads(line) for line in f if line.strip()]"
        except json.JSONDecodeError as exc:
            raise LoadError(f"This is not valid JSON: {exc}") from exc
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        records = [v for v in lists if v and isinstance(v[0], dict)]
        if data and len({len(v) for v in lists}) == 1 and len(lists) == len(data) and not records:
            code.append("df = pd.DataFrame(data)")
            return pd.DataFrame(data)
        if data and all(isinstance(v, dict) for v in data.values()):
            code.append("df = pd.DataFrame(data).reset_index(names='key')")
            return pd.DataFrame(data).reset_index(names="key")
        if records:
            longest = max(records, key=len)
            code.append(f"data = data[{next(k for k, v in data.items() if v is longest)!r}]")
            data = longest
        else:
            code.append("data = [data]")
            data = [data]
    if not isinstance(data, list) or not data:
        raise LoadError("The JSON file holds no table.")
    if all(isinstance(r, dict) for r in data):
        code.append("df = pd.json_normalize(data)")
        return pd.json_normalize(data)
    code.append("df = pd.DataFrame(data)")
    return pd.DataFrame(data)


MAX_UNPACKED = 4_000_000_000


def _unpack(raw: bytes, name: str) -> tuple[bytes, str]:
    """Contents and inner name of a compressed file that holds one table."""
    suffix = Path(name).suffix.lower()
    try:
        if suffix == ".zip":
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                files = [i for i in z.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX")]
                if len(files) != 1:
                    listed = ", ".join(i.filename for i in files[:8])
                    raise LoadError(f"The archive holds {len(files)} files ({listed}). Unzip it and load the one you need.")
                if files[0].file_size > MAX_UNPACKED:
                    raise LoadError("The unpacked file is larger than 4 GB.")
                return z.read(files[0]), Path(files[0].filename).name
        opener = {".gz": gzip.decompress, ".bz2": bz2.decompress, ".xz": lzma.decompress}[suffix]
        inner = Path(name).stem
        return opener(raw), inner
    except (OSError, EOFError, zipfile.BadZipFile, lzma.LZMAError) as exc:
        raise LoadError(f"Could not unpack {name}: {exc}") from exc


def _excel_header(raw_sheet: pd.DataFrame) -> int | list[int]:
    """Row with the column names: skips titles, and joins a second row of names under merged cells."""
    filled = raw_sheet.notna().sum(axis=1)
    if filled.max() < 2:
        return 0
    usual = int(filled[filled > 1].mode().max())
    start = int(np.flatnonzero(filled.to_numpy() >= max(2, 0.4 * usual))[0])
    top, rest = raw_sheet.iloc[start], raw_sheet.iloc[start + 1:]
    if len(rest) > 2 and top.isna().any():
        second = rest.iloc[0]
        text = second.dropna().map(lambda v: isinstance(v, str))
        body_numeric = rest.iloc[1:].apply(lambda c: c.map(lambda v: isinstance(v, (int, float)) and not pd.isna(v))).mean().gt(0.5)
        if len(text) and text.all() and second.notna().sum() > top.notna().sum() and body_numeric[second.notna()].any():
            return [start, start + 1]
    return start


def _read_excel(raw: bytes, header_row: int | str | None, engine: str = "openpyxl") -> list[tuple[str, pd.DataFrame, list[str], str]]:
    out = []
    with pd.ExcelFile(io.BytesIO(raw), engine=engine) as book:
        for sheet in book.sheet_names:
            notes: list[str] = []
            header: int | list[int] | None = header_row  # type: ignore[assignment]
            if header_row == AUTO:
                top = book.parse(sheet, header=None, nrows=30)
                if top.empty:
                    continue
                header = _excel_header(top)
                first = header if isinstance(header, int) else header[0]
                if first:
                    notes.append(f"Skipped {first} line(s) above the table. Set header_row if that is wrong.")
            df = book.parse(sheet, header=header)
            line = f"df = pd.read_excel('YOUR_FILE', sheet_name={sheet!r}, header={header!r})"
            loaded = list(df.columns)
            if header is None:
                df.columns = [f"col_{i}" for i in range(df.shape[1])]
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = ["_".join(str(p) for p in c if not str(p).startswith("Unnamed:")) or f"unnamed_{i}"
                              for i, c in enumerate(df.columns)]
                notes.append("Two rows of column names were joined with underscores.")
            if not (df.empty and not len(df.columns)):
                if loaded != list(df.columns):
                    line += f"\ndf.columns = {list(df.columns)!r}"
                out.append((str(sheet), df, notes, line))
    return out


def load_file(
    source: str | Path | bytes | BinaryIO,
    name: str | None = None,
    delimiter: str | None = None,
    header_row: int | str | None = AUTO,
) -> list[LoadedTable]:
    """Load one file. Excel workbooks give one table per non-empty sheet.

    Reads CSV and other delimited text, Excel, Parquet, Feather and JSON, also inside a
    .gz, .bz2, .xz or single-file .zip. Raises :class:`LoadError` with a readable message.
    """
    if name is None:
        name = Path(source).name if isinstance(source, (str, Path)) else getattr(source, "name", "dataset.csv")
    suffix = Path(name).suffix.lower()
    if suffix in (".pkl", ".pickle"):
        raise LoadError("Opening a pickle can run hidden code. If you trust the file, use qde.explore(pd.read_pickle(path)).")
    raw = _read_bytes(source)
    packed = suffix in PACKED_SUFFIXES
    if packed:
        raw, name = _unpack(raw, name)
        suffix = Path(name).suffix.lower()
    stem = Path(name).stem

    notes: list[str] = []
    code: list[str] = []
    try:
        if suffix in EXCEL_SUFFIXES:
            sheets = _read_excel(raw, header_row, "xlrd" if suffix == ".xls" else "openpyxl")
            tables = []
            for sheet, df, n, line in sheets:
                code = [line]
                table = _tidy(df, n, code)
                tables.append(LoadedTable(stem if len(sheets) == 1 else f"{stem} · {sheet}", table, n, "\n".join(code)))
            if not tables:
                raise LoadError("Every sheet in the workbook is empty.")
            return tables
        if suffix in PARQUET_SUFFIXES:
            df = pd.read_parquet(io.BytesIO(raw))
            code = ["df = pd.read_parquet('YOUR_FILE')"]
        elif suffix in FEATHER_SUFFIXES:
            df = pd.read_feather(io.BytesIO(raw))
            code = ["df = pd.read_feather('YOUR_FILE')"]
        elif suffix in JSON_SUFFIXES:
            df = read_json_table(raw, code)
        else:  # known text formats, and anything unknown that turns out to be readable text
            df, notes = read_text_table(raw, delimiter, header_row, code)
    except LoadError:
        raise
    except ImportError as exc:
        library = "xlrd" if suffix == ".xls" else "openpyxl" if suffix in EXCEL_SUFFIXES else "pyarrow"
        raise LoadError(f"Reading {suffix} needs the {library} library. Run: pip install {library}. Without internet, save the file as CSV "
                        "on a computer that can open it.") from exc
    except Exception as exc:  # third-party readers raise many different types
        raise LoadError(f"Could not read {name}: {exc}") from exc
    df = _tidy(df, notes, code)
    if packed and not code[0].startswith("df = pd.read_csv"):
        code.insert(0, "# Unpack the file first: this reads the file inside it")
    return [LoadedTable(stem, df, notes, "\n".join(code))]


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def to_parquet_bytes(df: pd.DataFrame) -> bytes:
    """Parquet needs one type per column, so mixed object columns are stored as text."""
    out = df.copy(deep=False)
    for col in out.columns:
        if out[col].dtype == object and pd.api.types.infer_dtype(out[col], skipna=True) not in ("string", "empty"):
            out[col] = out[col].astype("string")
    buffer = io.BytesIO()
    try:
        out.to_parquet(buffer, index=False)
    except ImportError as exc:
        raise LoadError("Writing Parquet needs the pyarrow library. Run: pip install pyarrow, or save as .csv.") from exc
    return buffer.getvalue()


EXCEL_MAX_ROWS = 1_048_575


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    if len(df) > EXCEL_MAX_ROWS:
        raise LoadError(f"Excel holds at most {EXCEL_MAX_ROWS:,} rows. Use CSV or Parquet.")
    out = df.copy(deep=False)
    for col in out.select_dtypes(include=["datetimetz"]).columns:
        out[col] = out[col].dt.tz_localize(None)
    buffer = io.BytesIO()
    try:
        out.to_excel(buffer, index=False, engine="openpyxl")
    except ImportError as exc:
        raise LoadError("Writing Excel needs the openpyxl library. Run: pip install openpyxl, or save as .csv.") from exc
    return buffer.getvalue()
