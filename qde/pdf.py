"""The report as an A4 PDF, drawn with matplotlib alone and in greys, so that it prints on any printer.

Text is measured before it is placed: long cells are wrapped, words wider than their
column are broken, and a row that does not fit moves to the next page. Nothing is cut off.
"""

from __future__ import annotations

import io
import logging
import textwrap
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.transforms import Affine2D

from .operations import OperationError
from .parsing import as_datetime, infer_text_type, is_text, parse_numeric
from .quality import DECIDE, FIX, KNOW, Issue, why
from .report import ReportData
from .structure import non_data_rows

PORTRAIT = (210 / 25.4 * 72, 297 / 25.4 * 72)  # A4 in points
LANDSCAPE = PORTRAIT[::-1]
MARGIN, FOOT = 40.0, 34.0
INK, SOFT, FAINT, FILL, PANEL = "#1f2a37", "#5b6675", "#dde4ec", "#a3b7cf", "#f4f6f9"
ACCENT, SLATE = "#c8364b", "#48617d"
#: (background, text) of a priority. The backgrounds also differ clearly in grey.
CHIP = {FIX: (ACCENT, "white"), DECIDE: (SLATE, "white"), KNOW: (FAINT, INK)}
MONO = 0.6021  # width of every character of DejaVu Sans Mono at size 1
LINE = 1.28  # line height as a multiple of the font size
MAX_PLOTS, MAX_NAMES = 60, 200
#: Used for characters that DejaVu Sans does not have, where the computer has them.
MORE_FONTS = ["Noto Sans CJK JP", "Noto Sans CJK SC", "Hiragino Sans", "PingFang SC", "Yu Gothic", "Microsoft YaHei", "Malgun Gothic",
              "WenQuanYi Zen Hei", "Arial Unicode MS"]


# ------------------------------------------------------------------------------ measuring and wrapping
@lru_cache(maxsize=1)
def _other_fonts() -> list[str]:
    there = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in MORE_FONTS if f in there]


def _families(data: ReportData) -> list[str]:
    """DejaVu Sans, which comes with matplotlib, and others only if the table needs their characters."""
    seen = "".join([data.name, *map(str, data.df.columns), *[i.examples + i.message for i in data.issues]])
    font = _font(False)
    return ["DejaVu Sans", *([] if all(font.get_char_index(ord(c)) for c in set(seen) if c.isprintable()) else _other_fonts())]


@lru_cache(maxsize=2)
def _font(bold: bool):  # noqa: ANN202
    found = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
    font = FT2Font(str(found))  # our own copy: the shared one changes size while matplotlib draws
    font.set_size(100, 72)
    return font


@lru_cache(maxsize=20_000)
def _advance(char: str, bold: bool) -> float:
    """Width of one character at size 1. A character from another font counts as a full square."""
    font = _font(bold)
    return font.load_char(ord(char)).linearHoriAdvance / 65_536 / 100 if font.get_char_index(ord(char)) else 1.0


def width(text: str, size: float, bold: bool = False) -> float:
    return size * sum(_advance(c, bold) for c in text)


def _clean(text: object) -> str:
    """Printable text on one paragraph per line, without the backticks used on screen."""
    lines = str(text).replace("`", "").replace("\r", "\n").split("\n")
    return "\n".join(" ".join("".join(c if c.isprintable() else " " for c in line).split()) for line in lines)


def wrap(text: object, limit: float, size: float, bold: bool = False) -> list[str]:
    """Lines that fit in ``limit`` points. A word that is too wide is broken; no character is lost."""
    out = []
    for paragraph in _clean(text).split("\n"):
        line = ""
        for word in paragraph.split(" "):
            joined = f"{line} {word}" if line else word
            if width(joined, size, bold) <= limit:
                line = joined
                continue
            if line:
                out.append(line)
            while width(word, size, bold) > limit and len(word) > 1:
                n = 1
                while n < len(word) and width(word[:n + 1], size, bold) <= limit:
                    n += 1
                nice = max((word.rfind(c, max(1, n // 2), n) + 1 for c in "_-/.,("), default=0)  # prefer a natural place
                n = nice if nice > 1 else n
                out.append(word[:n])
                word = word[n:]
            line = word
        out.append(line)
    return out


# ------------------------------------------------------------------------------ a page before it is drawn
@dataclass
class Text:
    x: float
    y: float  # baseline, in points from the bottom of the page
    text: str
    size: float
    bold: bool
    grey: str
    limit: float  # right edge the text must respect
    mono: bool = False


@dataclass
class Page:
    size: tuple[float, float]
    bottom: float = MARGIN + FOOT / 2
    title: str = ""
    items: list[Text] = field(default_factory=list)
    shapes: list[tuple] = field(default_factory=list)  # ("line" | "box", x, y, width, height, grey)
    draw: Callable[[Figure], None] | None = None
    free: float = 0.0  # where the empty part of the page starts, if something else may use it

    def add(self, x: float, y: float, text: str, size: float = 9, bold: bool = False, grey: str = INK, limit: float | None = None) -> None:
        if text:
            self.items.append(Text(x, y, text, size, bold, grey, limit or self.size[0] - MARGIN))

    def chip(self, x: float, y: float, text: str, size: float, priority: str, least: float = 0) -> float:
        """A small rounded label in the colour of a priority. Returns its width."""
        back, ink = CHIP[priority]
        inner = width(text, size, True)
        wide = max(inner + size * 1.3, least)
        self.shapes.append(("round", x, y - size * 0.45, wide, size * 1.75, back))
        self.add(x + (wide - inner) / 2, y, text, size, True, ink)
        return wide

    @property
    def top(self) -> float:
        return self.size[1] - MARGIN - (30 if self.title else 0)

    @property
    def texts(self) -> list[str]:
        return [i.text for i in self.items]

    @property
    def extents(self) -> list[tuple[float, float]]:
        return [(i.x + (MONO * i.size * len(i.text) if i.mono else width(i.text, i.size, i.bold)), i.limit) for i in self.items]

    @property
    def lowest(self) -> float:
        return min((i.y for i in self.items), default=self.top)


@dataclass
class Cell:
    """One cell: paragraphs of (text, bold, grey), wrapped one below the other."""

    parts: list[tuple[str, bool, str]]
    chip: str = ""  # drawn as the label of this priority

    def lines(self, limit: float, size: float) -> list[tuple[str, bool, str]]:
        return [(line, bold, grey) for text, bold, grey in self.parts if text for line in wrap(text, limit, size, bold)]


def layout_table(headers: list[str], widths: list[float], rows: list[list[object]], size: float = 7.5, shape: tuple[float, float] = LANDSCAPE,
                 title: str = "") -> list[Page]:
    """Pages of a table. ``widths`` are shares of the page. A row longer than a page continues on the next one."""
    usable, gap, step = shape[0] - 2 * MARGIN, 8.0, size * LINE
    edges = MARGIN + usable * np.concatenate([[0.0], np.cumsum(widths) / sum(widths)])
    pages: list[Page] = []
    y = 0.0

    def new_page() -> float:
        page = Page(shape, title=title)
        pages.append(page)
        for x, right, head in zip(edges, edges[1:], headers, strict=False):
            page.add(x, page.top - size, head, size, True, SOFT, limit=right)
        page.shapes.append(("line", MARGIN, page.top - size - 6, usable, 0, SOFT))
        return page.top - size - 8

    y = new_page()
    room = y - pages[0].bottom
    for row in rows:
        cells = [c if isinstance(c, Cell) else Cell([(str(c), False, INK)]) for c in row]
        lines = [c.lines(right - x - gap, size) for c, x, right in zip(cells, edges, edges[1:], strict=False)]
        tall = max(map(len, lines), default=0)
        if tall * step + 9 > y - pages[-1].bottom and tall * step + 9 <= room:
            y = new_page()
        start = 0
        while start < tall:
            fit = max(int((y - 5 - pages[-1].bottom) // step), 0)
            if fit == 0:
                y = new_page()
                continue
            for x, right, cell, source in zip(edges, edges[1:], lines, cells, strict=False):
                if source.chip:
                    if not start:
                        pages[-1].chip(x, y - 4 - size, source.chip, size, source.chip)
                    continue
                for k, (text, bold, grey) in enumerate(cell[start:start + fit]):
                    pages[-1].add(x, y - 4 - size - k * step, text, size, bold, grey, right - gap)
            used = min(fit, tall - start)
            y -= used * step + 4
            start += used
        y -= 5
        pages[-1].shapes.append(("line", MARGIN, y, usable, 0, FAINT))
    return pages


# ------------------------------------------------------------------------------ page 1
def _amount(n: int, total: int) -> str:
    share = 100 * n / max(total, 1)
    return f"{n:,} ({'under 0.1' if 0 < share < 0.1 else f'{share:.1f}'}%)"


def _names(columns: list, limit: int) -> str:
    return ", ".join(map(str, columns[:limit])) + (f" and {len(columns) - limit:,} more" if len(columns) > limit else "")


def _data_rows(data: ReportData) -> pd.DataFrame:
    _, extra = non_data_rows(data.df)
    return data.df[~np.isin(np.arange(len(data.df)), extra)] if len(extra) else data.df


def _date_ranges(data: ReportData) -> str:
    df, out = _data_rows(data), []
    for col in data.overview.time_columns[:4]:
        ts = as_datetime(df[col]).dropna()
        if len(ts):
            lo, hi = ts.min(), ts.max()
            days = lo == lo.normalize() and hi == hi.normalize()
            out.append(f"{lo.date() if days else str(lo)[:16]} to {hi.date() if days else str(hi)[:16]} ({col})")
    if len(data.overview.time_columns) > 4:
        out.append(f"and {len(data.overview.time_columns) - 4} more date columns")
    return "\n".join(out) or "No date column was recognised."


def first_page(data: ReportData) -> Page:
    """The size, the period, and the findings that need action. The rest is counted, not listed."""
    page, o = Page(PORTRAIT), data.overview
    left, right = MARGIN, PORTRAIT[0] - MARGIN
    y = PORTRAIT[1] - MARGIN - 10
    page.add(left, y, "DATA REPORT", 7.5, True, SOFT)
    y -= 25
    for line in wrap(data.name[:120], right - left, 22, True):
        page.add(left, y, line, 22, True)
        y -= 26
    page.add(left, y + 7, f"Made on {date.today()}. Every figure describes the data at that moment.", 8, grey=SOFT)
    y -= 10

    by = {p: [(n, i) for n, i in enumerate(data.issues) if i.priority == p] for p in (FIX, DECIDE, KNOW)}
    extra = len(data.df) - len(_data_rows(data))
    tiles = [("Rows", f"{len(data.df):,}", f"{extra:,} are not data" if extra else ""), ("Columns", f"{data.df.shape[1]:,}", ""),
             ("Missing values", f"{o.missing_pct:.1f}%", f"{o.missing_cells:,} cells"), ("Identical rows", f"{o.duplicate_rows:,}", "")]
    wide = (right - left - 3 * 10) / 4
    for k, (name, value, note) in enumerate(tiles):
        x = left + k * (wide + 10)
        page.shapes.append(("round", x, y - 58, wide, 58, PANEL))
        page.add(x + 11, y - 16, name, 7.5, grey=SOFT)
        page.add(x + 11, y - 37, value, min(17, 17 * (wide - 22) / max(width(value, 17, True), 1)), True)
        page.add(x + 11, y - 49, note, 7, grey=SOFT)
    y -= 80
    for name, value in [("Date range", _date_ranges(data))] + ([("Target", str(data.target))] if data.target else []):
        page.add(left, y, name, 8.5, True, SOFT)
        for line in wrap(value, right - left - 90, 8.5):
            page.add(left + 90, y, line, 8.5)
            y -= 12
    y -= 3
    page.add(left, y, "Findings", 8.5, True, SOFT)
    x = left + 90
    for priority, text in ((FIX, "to fix"), (DECIDE, "to decide"), (KNOW, "just to know")):
        x += page.chip(x, y, f"{len(by[priority])} {text}", 8, priority) + 7
    y -= 36
    page.add(left, y, "What needs action", 14, True)
    y -= 22
    if not by[FIX] and not by[DECIDE]:
        page.add(left, y, "Nothing needs action." + (" The next pages list what is good to know." if by[KNOW] else ""), 9.5)
        return page
    size, step, indent = 8.5, 11.2, 34
    explain = {FIX: "Fix: there is one right thing to do", DECIDE: "Decide: it depends on what the data means"}
    floor = {FIX: page.bottom + (110 if by[DECIDE] else 12), DECIDE: page.bottom + 12}  # some room is kept for the questions
    for priority in (FIX, DECIDE):
        found = by[priority]
        if not found:
            continue
        page.add(left, y, explain[priority], 9, True, SOFT)
        page.shapes.append(("line", left, y - 5, right - left, 0, FAINT))
        y -= 20
        for k, (n, issue) in enumerate(found):
            where = f" in {_names(issue.columns, 3)}" if issue.columns and issue.check not in WHOLE_ROWS else ""
            head = wrap(f"{issue.label}{where}" + (f": {issue.count:,}" if issue.count else ""), right - left - indent, size, True)
            body = wrap(textwrap.shorten(_clean(issue.message), 230, placeholder=" …"), right - left - indent, size)
            if y - step * (len(head) + len(body)) < floor[priority]:
                page.add(left, y, f"and {len(found) - k} more to {priority}: see the next pages", size, grey=SOFT)
                y -= step + 4
                break
            page.chip(left, y, str(n), size - 0.5, priority, least=22)
            for text, bold in [(t, True) for t in head] + [(t, False) for t in body]:
                page.add(left + indent, y, text, size, bold, INK if bold else SOFT)
                y -= step
            y -= 7
        y -= 8
    return page


def first_page_lines(data: ReportData) -> list[str]:
    return first_page(data).texts


# ------------------------------------------------------------------------------ findings
#: Findings about whole rows: their columns are all columns, or all but the identifier.
WHOLE_ROWS = {"Duplicate rows", "Copies hidden by an identifier", "Blank rows"}


def _columns_cell(issue: Issue, total: int) -> str:
    if issue.check in WHOLE_ROWS and len(issue.columns) == total:
        return "all columns"
    if issue.details is not None and {"columns", "observations"} <= set(issue.details):  # merged: one line per column
        lines = [f"{c}: {n:,}" for c, n in zip(issue.details["columns"], issue.details["observations"], strict=True)]
        return ("\n" if len(lines) <= 12 else ", ").join(lines[:MAX_NAMES] + ([f"and {len(lines) - MAX_NAMES:,} more: d.issues()"] if len(lines) > MAX_NAMES else []))
    return "\n".join([_names(issue.columns, MAX_NAMES)])


def layout_findings(data: ReportData) -> list[Page]:
    rows = []
    for n, i in enumerate(data.issues):
        todo = [(i.treatment, False, INK), (f"Code: see [{n}] on the last pages." if i.code else "", False, SOFT)]
        rows.append([str(n), Cell([(i.priority, True, INK)], i.priority), Cell([(i.label, True, INK)]), _columns_cell(i, data.df.shape[1]),
                     _amount(i.count, len(data.df)) if i.meta.get("rows_affected", i.count) <= len(data.df) and i.details is None else f"{i.count:,}",
                     Cell([(i.message, False, INK), (f"Examples: {i.examples}" if i.examples else "", False, SOFT)]),
                     Cell(todo), Cell([(why(i), False, SOFT)])])
    headers = ["No.", "Priority", "Problem", "Columns", "Count", "What was found", "What to do", "Why it matters"]
    return layout_table(headers, [3, 8.5, 11, 13, 8, 25, 23.5, 15], rows, title="All findings") if rows else []


# ------------------------------------------------------------------------------ missing values
def missing_pages(data: ReportData) -> list[Page]:
    df = _data_rows(data)
    counts = pd.Series(df.isna().to_numpy().sum(axis=0), index=range(df.shape[1]))
    gaps = counts[counts > 0].sort_values(ascending=False, kind="stable")
    complete = [df.columns[k] for k in counts.index[counts == 0]]
    pages, size = [], 8.0
    name_width, bar_x, bar_width = 190.0, MARGIN + 200, 210.0

    def new_page() -> tuple[Page, float]:
        page = Page(PORTRAIT, title="Missing values per column")
        pages.append(page)
        return page, page.top - 10

    page, y = new_page()
    intro = f"{len(gaps):,} of {df.shape[1]:,} columns have missing values. Red (dark in print) = missing."
    if any(i.check == "Placeholder for missing" for i in data.issues):
        intro += " Possible codes for missing, such as 999, are not counted here: see the findings."
    if len(df) < len(data.df):
        intro += f" The {len(data.df) - len(df):,} row(s) that are not data are left out."
    for line in wrap(intro, PORTRAIT[0] - 2 * MARGIN, size):
        page.add(MARGIN, y, line, size, grey=SOFT)
        y -= size * LINE
    y -= 8
    for k, n in gaps.iloc[:MAX_NAMES].items():
        lines = wrap(df.columns[k], name_width, size)
        if y - len(lines) * size * LINE < page.bottom:
            page, y = new_page()
        page.shapes += [("box", bar_x, y - 1.5, bar_width, 8, FAINT), ("box", bar_x, y - 1.5, max(bar_width * n / len(df), 0.8), 8, ACCENT)]
        page.add(bar_x + bar_width + 8, y, _amount(int(n), len(df)), size)
        for line in lines:
            page.add(MARGIN, y, line, size, limit=bar_x - 4)
            y -= size * LINE
        y -= 4
    y -= 6
    last = [f"and {len(gaps) - MAX_NAMES:,} more columns with missing values: d.overview()"] if len(gaps) > MAX_NAMES else []
    if complete:
        last.append(f"{len(complete):,} columns without missing values: {_names(complete, MAX_NAMES)}")
    for line in wrap("\n".join(last), PORTRAIT[0] - 2 * MARGIN, size):
        if y < page.bottom:
            page, y = new_page()
        page.add(MARGIN, y, line, size)
        y -= size * LINE
    page.free = y
    return pages


def matrix_pages(data: ReportData, host: Page | None = None) -> list[Page]:
    """The table as missingno draws it: one line per row, black = filled, white = missing. It goes on ``host`` when there is room."""
    df = _data_rows(data)
    share = df.isna().mean().to_numpy()
    if df.empty or not share.any():
        return []
    keep = np.sort(np.argsort(-share, kind="stable")[:40])
    step = np.unique(np.linspace(0, len(df) - 1, min(len(df), 2_000)).astype(int))
    filled = df.iloc[step, keep].notna().to_numpy()
    names = [str(df.columns[k]) for k in keep]
    if shared := host is not None and host.free - host.bottom > 400:
        page, y = host, host.free - 26
        page.add(MARGIN, y, "Where the values are missing", 15, True)
        y -= 18
    else:
        page = Page(PORTRAIT, title="Where the values are missing")
        y = page.top - 8
    intro = "One line per row of the table, in its own order. Black = there is a value, white = missing."
    if len(step) < len(df):
        intro += f" {len(step):,} of {len(df):,} rows are drawn, evenly spread."
    if len(keep) < df.shape[1]:
        intro += f" The {len(keep)} of {df.shape[1]:,} columns with most missing values."
    for line in wrap(intro, PORTRAIT[0] - 2 * MARGIN, 8):
        page.add(MARGIN, y, line, 8, grey=SOFT)
        y -= 8 * LINE

    def draw(fig: Figure) -> None:
        ax = fig.add_axes((*_share(MARGIN + 40, page.bottom + 20), *_share(PORTRAIT[0] - 2 * MARGIN - 70, y - page.bottom - 130)))
        wide = np.repeat(filled, 8, axis=1)
        wide[:, ::8] = False  # a thin white line between two columns
        ax.imshow(wide, cmap="gray_r", vmin=0, vmax=1, aspect="auto", interpolation="nearest", extent=(0, len(names), len(df), 0))
        ax.xaxis.tick_top()
        ax.set_xticks(np.arange(len(names)) + 0.5, [_short(n, 125, 6.5) for n in names], rotation=45, ha="left", fontsize=6.5)
        ax.set_yticks([0, len(df)], ["1", f"{len(df):,}"], fontsize=7)
        ax.tick_params(length=0)
        ax.set_ylabel("row", fontsize=7)

    page.draw = draw
    return [] if shared else [page]


# ------------------------------------------------------------------------------ dates per identifier
def day_pages(data: ReportData) -> list[Page]:
    """The chart of missing dates with its code underneath, then the full list when the chart cannot hold it."""
    from .basic import DARK, QUIET, days_headline, days_subtitle, draw_days
    from .fixes import days_chart
    from .temporal import days_table, presence

    df, pages = _data_rows(data), []
    for n, issue in enumerate(data.issues):
        if issue.check != "Missing dates by identifier" or "entity" not in issue.meta:
            continue
        entity, period = issue.meta["entity"], issue.meta["period"]
        grid, shown, dates = presence(df, entity, period, rows=30)
        table, total = days_table(df, entity, period)
        short = int((table["missing"] > 0).sum())
        page = Page(PORTRAIT)
        y = PORTRAIT[1] - MARGIN - 14
        for line in wrap(days_headline(str(entity), short, len(table), total), PORTRAIT[0] - 2 * MARGIN, 16, True):
            page.add(MARGIN, y, line, 16, True, DARK)
            y -= 20
        for line in wrap(days_subtitle(shown, entity, len(table)) + f". Finding [{n}].", PORTRAIT[0] - 2 * MARGIN, 9):
            page.add(MARGIN, y, line, 9, grey=QUIET)
            y -= 12
        height = 14 + 11.5 * len(shown)
        floor = y - 8 - height

        def draw(fig: Figure, grid: np.ndarray = grid, shown: pd.DataFrame = shown, dates: list[str] = dates, floor: float = floor, height: float = height,
                 labels: tuple = (entity, period)) -> None:
            names = shown[labels[0]].astype(str).tolist()
            side = min(12 + max(width(s[:18], 7.5, True) for s in names), 100)
            ax = fig.add_axes((*_share(MARGIN + side, floor), *_share(PORTRAIT[0] - 2 * MARGIN - side - 62, height)))
            draw_days(ax, grid, names, shown["missing days"].tolist(), dates, 7.5)
            ax.set_xlabel(str(labels[1]), fontsize=7.5, color=QUIET, labelpad=5)

        page.draw = draw
        pages.append(page)
        y = floor - 46
        code = ["# Code for this chart", *days_chart(entity, period, issue.meta["number"]).split("\n")]
        if y - len(code) * 9.4 < page.bottom:
            page = Page(PORTRAIT, title="Code for the chart of missing dates")
            pages.append(page)
            y = page.top - 8
        page.shapes.append(("round", MARGIN - 8, y - (len(code) - 1) * 9.4 - 6, PORTRAIT[0] - 2 * MARGIN + 16, len(code) * 9.4 + 9, PANEL))
        size = min(6.9, (PORTRAIT[0] - 2 * MARGIN) / (MONO * max(map(len, code))))
        for k, line in enumerate(code):
            page.items.append(Text(MARGIN, y, line, size, k == 0, INK, PORTRAIT[0] - MARGIN, mono=True))
            y -= 9.4
        if issue.count and (len(table) > len(shown) and short > len(shown) or shown["missing days"].str.len().max() > 40 or short > 3):
            rows = [[str(r[entity]), f"{r['days']:,}", f"{r['missing']:,}", str(r["missing days"])] for r in issue.details.head(MAX_NAMES).to_dict("records")]
            if len(issue.details) > MAX_NAMES:
                rows.append([f"and {len(issue.details) - MAX_NAMES:,} more: d.days()", "", "", ""])
            pages += layout_table([str(entity), "Dates", "Missing", "Which ones it lacks"], [3, 1.2, 1.2, 8], rows, 8, PORTRAIT, "Missing dates in full")
    return pages


# ------------------------------------------------------------------------------ one small plot per flagged column
def flagged_columns(data: ReportData) -> list[tuple[object, list[int]]]:
    """(column, numbers of its findings), the most urgent first."""
    found: dict[object, list[int]] = {}
    if not data.df.columns.is_unique:
        return []
    for n, issue in enumerate(data.issues):
        if issue.check not in WHOLE_ROWS:
            for col in dict.fromkeys(issue.columns):
                if col in data.df.columns:
                    found.setdefault(col, []).append(n)
    return list(found.items())


def _short(text: object, limit: float, size: float) -> str:
    text = _clean(text).replace("\n", " ")
    if width(text, size) <= limit:
        return text
    while text and width(text + "…", size) > limit:
        text = text[:-1]
    return text + "…"


def _number(v: float) -> str:
    return f"{v:,.0f}" if abs(v) < 1e15 and (v == round(v) or abs(v) >= 1_000) else f"{v:,.4g}"


def _tick(v: float, _: object = None) -> str:
    for size, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= size:
            return f"{v / size:.4g}{unit}"
    return f"{v:.4g}"


def _histogram(ax, x: pd.Series, codes: list[float], split: pd.Series | None) -> str:  # noqa: ANN001
    """Bars over the usual range. Values outside it are counted in the note, never silently dropped."""
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    shown, notes = x[~x.isin(codes)], []
    for code in codes:
        if (n := int((x == code).sum())):
            notes.append(f"{n:,} × {_number(code)}")
    if shown.empty:
        ax.set_axis_off()
        return "Only codes: " + ", ".join(notes)
    q1, q3 = shown.quantile(0.25), shown.quantile(0.75)
    spread = 6 * (q3 - q1) if q3 > q1 else np.inf
    lo, hi = max(shown.min(), q1 - spread), min(shown.max(), q3 + spread)
    body = shown[shown.between(lo, hi)]
    if len(outside := shown.drop(body.index) if shown.index.is_unique else shown[~shown.between(lo, hi)]):
        notes.append(f"{len(outside):,} from {_number(outside.min())} to {_number(outside.max())}" if outside.nunique() > 1
                     else f"{len(outside):,} × {_number(outside.iloc[0])}")
    if (body == body.round()).all() and body.max() < 2**52:  # whole numbers: each bar covers the same number of them
        each = max(int(np.ceil((body.max() - body.min() + 1) / 30)), 1)
        bins = np.arange(body.min() - 0.5, body.max() + each, each)
    else:
        bins = np.linspace(body.min(), body.max(), 31) if body.max() > body.min() else 3
    if split is not None:
        for value, style in ((0.0, {"color": FILL, "histtype": "stepfilled"}), (1.0, {"color": ACCENT, "histtype": "step", "linewidth": 1.3})):
            part = body[split.reindex(body.index) == value]
            if len(part):
                ax.hist(part, bins=bins, weights=np.full(len(part), 100 / len(part)), label=f"target {int(value)}", **style)
        ax.legend(fontsize=5.5, frameon=False, handlelength=1.2, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 0.97), borderpad=0)
        ax.set_ylabel("% of group", fontsize=6)
    else:
        ax.hist(body, bins=bins, color=FILL, edgecolor=PANEL, linewidth=0.5)
        ax.set_ylabel("rows", fontsize=6)
    ax.locator_params(axis="x", nbins=4)
    ax.xaxis.set_major_formatter(_tick)
    ax.yaxis.set_major_formatter(_tick)
    return "Not drawn: " + ", ".join(notes) if notes else ""


def _dates(ax, ts: pd.Series) -> str:  # noqa: ANN001
    ts = ts.dropna()
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)
    span = (ts.max() - ts.min()).days
    unit, name = ("Y", "year") if span > 3_650 else ("M", "month") if span > 120 else ("D", "day") if span > 2 else ("h", "hour")
    counts = ts.dt.to_period(unit).value_counts().sort_index()
    if len(counts) > 1 and (counts.index[-1] - counts.index[0]).n < 5_000:
        counts = counts.reindex(pd.period_range(counts.index[0], counts.index[-1], freq=counts.index.freq), fill_value=0)
    ax.stairs(counts.to_numpy(), np.arange(len(counts) + 1) - 0.5, fill=True, facecolor=FILL, edgecolor="none")
    ticks = sorted({0, len(counts) - 1})
    ax.set_xticks(ticks, [str(counts.index[k]) for k in ticks])
    for label, side in zip(ax.get_xticklabels(), ("left", "right"), strict=False):
        label.set_ha(side if len(ticks) > 1 else "center")
    ax.set_ylim(bottom=0)
    ax.set_xlim(-0.5, len(counts) - 0.5)
    ax.yaxis.set_major_formatter(_tick)
    ax.set_ylabel(f"rows per {name}", fontsize=6)
    return ""


def _bars(ax, s: pd.Series, marked: set[str], room: float) -> str:  # noqa: ANN001
    """The commonest values, plus the ones a finding is about."""
    counts = s.dropna().astype(str).value_counts()
    if len(counts) == s.notna().sum() and len(counts) > 12:
        ax.set_axis_off()
        lines = [_short(v, room * 1.5, 7) for v in counts.index[:5]]
        ax.text(0, 0.95, "Every value is different, for example:\n" + "\n".join(lines), fontsize=7, va="top", transform=ax.transAxes)
        return ""
    named = [v for v in counts.index if v in marked and v not in counts.index[:4]][:4]
    top = [v for v in counts.index if v not in named][:8 - len(named)]
    shown = counts.loc[[*top, *named]]
    shown = shown.sort_values(ascending=False, kind="stable")
    y = np.arange(len(shown))[::-1]
    ax.barh(y, shown.to_numpy(), color=FILL, edgecolor="none", height=0.7)
    for at, n in zip(y, shown.to_numpy(), strict=True):
        ax.text(n, at, f" {n:,}", va="center", fontsize=5.8)
    ax.set_yticks(y, [_short(repr(v) if v != v.strip() else v or "(empty text)", room * 0.42, 6) for v in shown.index])
    ax.set_xlim(0, shown.max() * 1.3)
    ax.set_ylim(-0.6, max(len(shown), 3) - 0.4)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    ax.spines["bottom"].set_visible(False)
    rest = len(counts) - len(shown)
    return f"and {rest:,} other values in {int(counts.sum() - shown.sum()):,} rows" if rest else ""


def _plot(ax, data: ReportData, df: pd.DataFrame, col: object, numbers: list[int], room: float) -> str:  # noqa: ANN001
    s = df[col]
    if not s.notna().any():
        ax.set_axis_off()
        ax.text(0, 0.95, "No values in this column.", fontsize=7, va="top", transform=ax.transAxes)
        return ""
    mine = [data.issues[n] for n in numbers]
    codes = [float(v) for i in mine if i.check == "Placeholder for missing" and len(i.columns) == 1 for v in i.meta.get("values", [])
             if isinstance(v, (int, float))]
    split = None
    if data.target in df.columns and any(i.check == "Possible leak" for i in mine):
        split = df[data.target].astype("float64")
    if pd.api.types.is_datetime64_any_dtype(s) or col in data.overview.time_columns or is_text(s) and infer_text_type(s) == "datetime":
        return _dates(ax, as_datetime(s))
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and not pd.api.types.is_complex_dtype(s):
        return _histogram(ax, s.astype("float64"), codes, split)
    if is_text(s) and infer_text_type(s) == "numeric":
        x = parse_numeric(s).values.astype("float64")
        bad = int(s.notna().sum() - x.notna().sum())
        note = _histogram(ax, x, codes, split)
        return "; ".join(t for t in (note, f"{bad:,} not a number" if bad else "") if t)
    marked = {str(v) for i in mine for v in (i.meta.get("mapping") or i.meta.get("rare") or [])}
    return _bars(ax, s, marked, room)


def plot_pages(data: ReportData) -> list[Page]:
    flagged = flagged_columns(data)
    df = _data_rows(data).reset_index(drop=True)
    across, down = 3, 4
    pages = []
    for start in range(0, min(len(flagged), MAX_PLOTS), across * down):
        part = flagged[:MAX_PLOTS][start:start + across * down]
        page = Page(PORTRAIT, title="Columns with a finding")
        intro = "The numbers are those of the findings table. Values far outside the usual range are counted below the plot instead of drawn."
        if len(flagged) > MAX_PLOTS:
            intro += f" The first {MAX_PLOTS} of {len(flagged):,} flagged columns are drawn."
        y = page.top - 6
        for line in wrap(intro, PORTRAIT[0] - 2 * MARGIN, 7.5):
            page.add(MARGIN, y, line, 7.5, grey=SOFT)
            y -= 10
        cell_w, cell_h = (PORTRAIT[0] - 2 * MARGIN + 14) / across, (y - page.bottom) / down
        boxes = []
        for k, (col, numbers) in enumerate(part):
            x, top = MARGIN + (k % across) * cell_w, y - (k // across) * cell_h - 20
            page.shapes.append(("round", x - 7, y - (k // across + 1) * cell_h + 1, cell_w - 6, cell_h - 7, PANEL))
            for line in wrap(col, cell_w - 14, 8, True)[:2]:
                page.add(x, top, line, 8, True)
                top -= 10
            labels = "; ".join(f"[{n}] {data.issues[n].label}" for n in numbers)
            for line in wrap(labels, cell_w - 14, 6)[:3]:
                page.add(x, top, line, 6, grey=SOFT)
                top -= 7.6
            floor = y - (k // across + 1) * cell_h + 16
            boxes.append((col, numbers, x, floor, cell_w - 14, top - floor))

        def draw(fig: Figure, boxes: list = boxes) -> None:
            for col, numbers, x, floor, w, h in boxes:
                s = df[col]
                texty = not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s) and \
                    not (is_text(s) and infer_text_type(s) in ("numeric", "datetime"))
                pad = w * 0.45 if texty and s.nunique() < s.notna().sum() or pd.api.types.is_bool_dtype(s) else 32 if not texty else 0
                ax = fig.add_axes((*_share(x + pad, floor + 12), *_share(w - pad, h - 14)))
                ax.tick_params(labelsize=6, length=2, width=0.5, color=SOFT)
                ax.spines[["top", "right"]].set_visible(False)
                ax.spines[["left", "bottom"]].set(linewidth=0.6, color="#b9c3cf")
                try:
                    note = _plot(ax, data, df, col, numbers, w)
                except Exception as exc:  # one column that cannot be drawn must not cost the report
                    ax.clear()
                    ax.set_axis_off()
                    note = f"This column could not be drawn ({type(exc).__name__})."
                if note:
                    px, py = _share(x, floor - 7)
                    fig.text(px, py, _short(note, w, 6), fontsize=6, color=SOFT)

        page.draw = draw
        pages.append(page)
    return pages


def _share(x: float, y: float) -> tuple[float, float]:
    return x / PORTRAIT[0], y / PORTRAIT[1]


# ------------------------------------------------------------------------------ code to copy
def code_pages(data: ReportData) -> list[Page]:
    """The code of every finding in a typewriter font. One line on paper is one line of code, so it can be copied."""
    from .fixes import HEADER, LINE as LONGEST, heading, in_order

    found = in_order(data.issues)
    if not found:
        return []
    size, step, usable = 7.6, 10.2, PORTRAIT[0] - 2 * MARGIN
    pages: list[Page] = []

    def new_page() -> tuple[Page, float]:
        page = Page(PORTRAIT, title="Code to copy")
        pages.append(page)
        return page, page.top - 6

    def panel(page: Page, first: float, last: float) -> None:
        page.shapes.append(("round", MARGIN - 8, last - 4.5, usable + 16, first - last + 15, PANEL))

    page, y = new_page()
    for line in wrap("df is your table. Lines without # run as they are: they have one sensible reading. Lines with # are choices: remove the # from "
                     "the one you want. The order matters, so work from top to bottom. d.fixes(\"fixes.py\") writes the same code to a file.", usable, 8.5):
        page.add(MARGIN, y, line, 8.5, grey=SOFT)
        y -= 11.5
    y -= 4
    blocks = [("", HEADER), *[(heading(n, i), i.code) for n, i in found]]
    for title, code in blocks:
        lines = ([title] if title else []) + code.split("\n")
        if y - min(len(lines), 30) * step < page.bottom:
            page, y = new_page()
        ink = ACCENT if "FIX:" in title[:12] else SLATE if "DECIDE:" in title[:16] else INK
        first = y
        for k, line in enumerate(lines):
            if y < page.bottom:
                panel(page, first, y + step)
                page, y = new_page()
                first = y
            colour = ink if k == 0 and title else SOFT if line.startswith("#") else INK
            fit = min(size, usable / (MONO * max(len(line), LONGEST)))  # a very long text is made smaller, never cut
            page.items.append(Text(MARGIN, y, line, fit, k == 0 and bool(title), colour, PORTRAIT[0] - MARGIN, mono=True))
            y -= step
        panel(page, first, y + step)
        y -= 13
    return pages


# ------------------------------------------------------------------------------ last page
def last_pages(data: ReportData) -> list[Page]:
    rows = [["Changed", text] for text in data.changes or ["Nothing. This is the data as it was loaded."]]
    rows += [["Not checked", text] for text in data.unchecked]
    return layout_table(["", ""], [1, 5], rows, 8.5, PORTRAIT, "What was changed and what was not checked")


# ------------------------------------------------------------------------------ drawing
def _draw(page: Page, number: int, total: int, name: str) -> Figure:
    w, h = page.size
    fig = Figure(figsize=(w / 72, h / 72))
    for kind, x, y, dx, dy, grey in page.shapes:
        if kind == "round":
            points = Affine2D().scale(1 / 72) + fig.dpi_scale_trans
            fig.add_artist(FancyBboxPatch((x, y), dx, dy, boxstyle=f"round,pad=0,rounding_size={min(dy / 2, 5)}", transform=points, facecolor=grey,
                                          edgecolor="none", zorder=-2))  # behind the plots
        elif kind == "line":
            fig.add_artist(Line2D([x / w, (x + dx) / w], [y / h, y / h], color=grey, linewidth=0.6))
        else:
            fig.add_artist(Rectangle((x / w, y / h), dx / w, dy / h, transform=fig.transFigure, linewidth=0.5,
                                     facecolor=grey if kind == "box" else "none", edgecolor="none" if kind == "box" else grey))
    if page.title:
        fig.text(MARGIN / w, 1 - (MARGIN + 10) / h, page.title, fontsize=15, fontweight="bold", color=INK)
    fig.add_artist(Line2D([MARGIN / w, 1 - MARGIN / w], [36 / h, 36 / h], color=FAINT, linewidth=0.6))
    for i in page.items:
        extra = {"family": ["DejaVu Sans Mono", *_other_fonts()] if not i.text.isascii() else "DejaVu Sans Mono"} if i.mono else {}
        fig.text(i.x / w, i.y / h, i.text, fontsize=i.size, fontweight="bold" if i.bold else "normal", color=i.grey, **extra)
    fig.text(MARGIN / w, 24 / h, _short(name, w - 2 * MARGIN - 80, 7), fontsize=7, color=SOFT)
    fig.text(1 - MARGIN / w, 24 / h, f"Page {number} of {total}", fontsize=7, color=SOFT, ha="right")
    if page.draw:
        page.draw(fig)
    return fig


def write(data: ReportData | None, path: str | Path) -> Path:
    """Draw all pages, then write the file in one step."""
    path = Path(path).expanduser()
    if data is None:
        raise OperationError("This report was made without its data. Call d.report() again.")
    if path.suffix.lower() != ".pdf":
        raise OperationError(f"The name must end in .pdf, not '{path.name}'.")
    if not path.parent.is_dir():
        raise OperationError(f"There is no folder '{path.parent}'.")
    settings = {"font.family": _families(data), "text.parse_math": False, "text.usetex": False, "pdf.fonttype": 42, "axes.unicode_minus": False,
                "axes.facecolor": "none", "figure.facecolor": "white", "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
                "xtick.labelcolor": INK, "ytick.labelcolor": INK}
    buffer = io.BytesIO()
    log = logging.getLogger("matplotlib.font_manager")
    level = log.level
    with rc_context(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Glyph .* missing from")
        import matplotlib

        log.setLevel(logging.ERROR)  # a substitute font without a bold face is no news
        matplotlib.rcdefaults()  # a dark or seaborn style in the notebook must not reach the paper
        matplotlib.rcParams.update(settings)
        try:
            _pages_to(buffer, data)
        finally:
            log.setLevel(level)
    path.write_bytes(buffer.getvalue())
    return path


def _pages_to(buffer: io.BytesIO, data: ReportData) -> None:
    pages = [first_page(data), *layout_findings(data), *day_pages(data), *(gaps := missing_pages(data)), *matrix_pages(data, gaps[-1]), *plot_pages(data), *last_pages(data), *code_pages(data)]
    with PdfPages(buffer, metadata={"Title": f"Data report: {data.name}"}) as pdf:
        for n, page in enumerate(pages, start=1):
            pdf.savefig(_draw(page, n, len(pages), data.name))
