"""The import-friendly interface: ``import qde; d = qde.load("file.csv")``.

An :class:`Explorer` holds the untouched original, the current version, an undo
history and a log. Methods that change data print what they did and return the
explorer, so they can be chained. Everything else returns a DataFrame or a figure.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from . import cleaning, combine, loading, profiling, quality, temporal
from . import operations as ops
from .operations import OperationError, OpResult
from .parsing import as_datetime

if TYPE_CHECKING:
    import plotly.graph_objects as go
    from matplotlib.figure import Figure

HELP = """\
LOAD        d = qde.load("file.csv")            CSV, Excel, Parquet, JSON; sheet=, delimiter=, header_row=
            d = qde.explore(df)                 an existing DataFrame (copied, never modified)
LOOK        d.overview()                        summary sentences and one row per column
            d.describe()                        statistics of the numeric columns
            d.issues()   d.rows(3)              quality findings, and the rows behind finding 3
            d.time()     d.gaps()  d.coverage() frequency, missing intervals, dates per identifier
            d.days()                            does every stock have the same days? which ones are missing?
PLOT        d.plot("close")                     histogram, bar or line, chosen from the columns
            d.plot("date", "close", color="ticker")
            d.charts()                          a suggested set
            d.missing()  d.missing("heatmap")   missingno: matrix, bar, heatmap, dendrogram
            d.missing("days")                   which stock lacks which day, ready for a slide, with its code
            d.correlation()                     static=True on any chart: matplotlib instead of Plotly
CHECK       d = qde.explore(df, target="y")     0/1 target: possible leaks appear in d.issues()
            d.auc()                             how well each column alone separates it
            d.leaks("target", time="date")      features to check before modelling
            d.report()                          one page: what is wrong, changed, open and not checked
            d.report().to_pdf("report.pdf")     the same with the full table and plots, on A4
FIX         d.fixes()    d.fixes("fixes.py")    pandas code for every finding, to copy and adjust
CLEAN       d.safe_steps()   d.clean()          list, then apply, the fixes that need no decision
            d.replace("volume", {-999: None})   None means missing
            d.fill("close", "forward fill", by="ticker", order="date")
            d.convert("date", "datetime", dayfirst=True)
            d.outliers("close", "flag", by="ticker")
            d.fix_units("close")                correct the unit errors that d.issues() lists
            d.drop_missing("close")   d.drop_duplicates(["ticker", "date"])
SHAPE       d.filter("close > 100")   d.remove("volume < 0")   d.sort(["ticker", "date"])
            d.select([...])   d.drop([...])   d.rename({"px": "price"})
            d.create("range", "(high - low) / close")
            d.transform("close", "% change from previous", by="ticker", order="date")
RETURN DF   d.group("ticker", "close", ["mean", "std"])
            d.pivot("date", "ticker", "close")   d.unpivot(["date"], ["bid", "ask"])
            t = d.transpose()                   rows become columns, as a new explorer
COMBINE     qde.check_merge(a, b, on="ticker")  exact row counts and warnings before joining
            c = a.merge(b, left_on="ticker", right_on="symbol")
            qde.concat({"a": a, "b": b})   qde.schemas({"a": a, "b": b})   qde.compare(a, b, on="id")
KEEP        d.df   d.original   d.log   d.undo()   d.reset()
            d.save("clean.csv")   d.script("steps.py", plain=True)
"""


def help() -> None:  # noqa: A001 - qde.help() is what people try first
    """Print every command."""
    print(HELP)


def _has(library: str) -> bool:
    """Is an optional library installed? Checked without importing it."""
    try:
        return find_spec(library) is not None
    except (ImportError, ValueError):
        return False


def _list(value: str | list[str] | tuple[str, ...] | None) -> list[str]:
    return [] if value is None else [value] if isinstance(value, str) else list(value)


def load(path: str | Path, sheet: str | int | None = None, delimiter: str | None = None,
         header_row: int | str | None = loading.AUTO,
         quiet: bool = False, target: str | None = None) -> Explorer:
    """Load CSV or other delimited text, Excel, Parquet, Feather or JSON, also compressed.

    ``header_row`` is found by itself; set the 0-based line with the column names, or
    ``None`` if the file has no names, when the notes show a wrong guess. For a workbook with
    several sheets, choose one with ``sheet`` (name or position); the first is the default.
    ``target`` names a 0/1 column to measure every other column against.
    """
    tables = loading.load_file(path, delimiter=delimiter, header_row=header_row)
    names = [t.name.split(" · ", 1)[-1] for t in tables]
    position = 0
    if isinstance(sheet, int):
        if not 0 <= sheet < len(tables):
            raise loading.LoadError(f"There is no sheet {sheet}; the workbook has {len(tables)}.")
        position = sheet
    elif sheet is not None:
        if sheet not in names or len(tables) == 1 and Path(path).suffix.lower() not in loading.EXCEL_SUFFIXES:
            raise loading.LoadError(f"There is no sheet {sheet!r}. Sheets: {', '.join(names)}.")
        position = names.index(sheet)
    table = tables[position]
    if len(tables) > 1 and sheet is None:
        table.notes.append(f"Loaded the first sheet of {', '.join(names)}. Choose another with sheet=.")
    out = Explorer(table.df, table.name, table.notes, quiet, target)
    options = "".join(f", {k}={v!r}" for k, v in (("delimiter", delimiter),) if v is not None)
    if header_row != loading.AUTO:
        options += f", header_row={header_row!r}"
    out._ds.plain_load, out._path = table.plain, Path(path).as_posix()
    out._load_code = f"df = load_file({Path(path).as_posix()!r}{options})[{position}].df"
    return out


def explore(df: pd.DataFrame, name: str = "data", quiet: bool = False, target: str | None = None) -> Explorer:
    """Explore an existing DataFrame. It is copied, so yours never changes.

    With a 0/1 ``target``, columns that separate it almost alone are listed as possible leaks.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a DataFrame, got {type(df).__name__}. Use qde.load() for files.")
    notes: list[str] = []
    code = ["df = df.copy()  # your DataFrame"]
    out = Explorer(loading._tidy(df.copy(), notes, code), name, notes, quiet, target)
    out._ds.plain_load = "\n".join(code)
    return out


def _frame(data: Explorer | pd.DataFrame) -> pd.DataFrame:
    return data.df if isinstance(data, Explorer) else data


class Explorer:
    """One dataset with its original, current version, undo history and log."""

    def __init__(self, df: pd.DataFrame, name: str = "data", notes: list[str] | None = None, quiet: bool = False,
                 target: str | None = None) -> None:
        if target is not None:
            ops._need(df, target)
        self.target = target
        self._ds = cleaning.Dataset(name, df, notes or [])
        self._load_code = ""
        self._path = "YOUR_FILE"
        self._cache: dict[tuple[str, str], Any] = {}
        self.quiet = quiet
        self._told = False
        for note in self._ds.notes:
            self._say(note)
        if target is not None and not self._binary_target():
            self._say(f"The target '{target}' is not 0/1, so the AUC of each column is not computed. d.leaks() works with any target.")

    def _binary_target(self) -> bool:
        from .leaks import is_binary

        return self.target in self._ds.current.columns and is_binary(self._ds.current[self.target])

    # ---------------------------------------------------------------- state
    @property
    def df(self) -> pd.DataFrame:
        """The current data, as a copy you may change freely."""
        return self._ds.current.copy()

    @property
    def original(self) -> pd.DataFrame:
        """The data as loaded."""
        return self._ds.original.copy()

    @property
    def name(self) -> str:
        return self._ds.name

    @property
    def shape(self) -> tuple[int, int]:
        return self._ds.current.shape

    @property
    def columns(self) -> list[str]:
        return list(self._ds.current.columns)

    @property
    def log(self) -> pd.DataFrame:
        """Every change so far."""
        return self._ds.log_table().drop(columns=["code", "plain"], errors="ignore")

    def __len__(self) -> int:
        return len(self._ds.current)

    def __getitem__(self, key: Any) -> Any:
        return self._ds.current[key].copy()

    def __repr__(self) -> str:
        steps = len(self._ds.log)
        return f"<{self.name}: {len(self):,} rows × {self.shape[1]} columns, {steps} change{'' if steps == 1 else 's'}>"

    def _repr_html_(self) -> str:
        from html import escape

        return f"<p>{escape(repr(self)[1:-1])}</p>{self._ds.current.head()._repr_html_()}"

    def _say(self, text: str) -> None:
        if not self.quiet:
            print(text.replace("`", ""))

    def _cached(self, key: str, make: Any) -> Any:
        full = (key, self._ds.version)
        if full not in self._cache:
            self._cache = {k: v for k, v in self._cache.items() if k[1] == self._ds.version}
            self._cache[full] = make()
        return self._cache[full]

    def _apply(self, result: OpResult, mode: str = "Manual") -> Explorer:
        entry = self._ds.apply(result, mode)
        self._say(f"{entry.step}. {entry.action}")
        return self

    # ---------------------------------------------------------------- look
    def overview(self) -> pd.DataFrame:
        """Print what the dataset is and return one row per column."""
        o = self._cached("overview", lambda: profiling.overview(self._ds.current))
        self._say("\n".join(o.sentences))
        return o.summary.copy()

    def describe(self) -> pd.DataFrame:
        """Statistics of the numeric columns, with tails, skew and kurtosis."""
        return profiling.describe_numeric(self._ds.current)

    def describe_categories(self) -> pd.DataFrame:
        """Most and least common values of the text and category columns."""
        return profiling.describe_categorical(self._ds.current)

    def _issues(self) -> list[quality.Issue]:
        return self._cached("issues", self._find_issues)

    def _find_issues(self) -> list[quality.Issue]:
        from .fixes import attach

        df = self._ds.current
        return attach(quality.summarize(quality.run_checks(df, self.target)), df, self.target)

    def issues(self, column: str | None = None) -> pd.DataFrame:
        """Quality findings: what to fix, what to decide, what to just know. The index is the number to pass to :meth:`rows`."""
        found = self._issues()
        if not found:
            self._say("No problems found by the automatic checks.")
            return pd.DataFrame()
        out = quality.issues_table(found, len(self))
        if column is not None:
            ops._need(self._ds.current, column)
            out = out[[column in i.columns for i in found]]
        return out

    def rows(self, issue: int, context: int = 0) -> pd.DataFrame:
        """The rows behind a finding (up to 2,000), with ``context`` neighbours on each side."""
        found = self._issues()
        if not 0 <= issue < len(found):
            raise OperationError(f"There is no finding {issue}. d.issues() lists {len(found)}, numbered from 0.")
        item = found[issue]
        self._say(f"{item.severity}: {item.message}")
        if item.code:
            self._say(item.code)
        if item.check == "Unit errors" and not context:
            return item.details.copy()  # with the values before and after
        if not len(item.rows):
            return item.details.copy() if item.details is not None else pd.DataFrame()
        positions = sorted({p + k for p in item.rows.tolist() for k in range(-context, context + 1) if 0 <= p + k < len(self)})
        return self._ds.current.iloc[positions].copy()

    def fixes(self, path: str | Path | None = None) -> str:
        """Plain pandas code for every finding, ready to copy. With ``path`` it is also written to a file.

        Lines that run have one sensible reading; choices are comments to switch on.
        ``d.rows(3)`` prints the code of finding 3 alone.
        """
        from .fixes import script

        code = script(self._issues())
        self._say(code)
        if path is not None:
            Path(path).expanduser().write_text(code, encoding="utf-8")
        return code

    def report(self, path: str | Path | None = None) -> Report:
        """One page: what a row is, what is wrong, what changed, what is open and what was not checked.

        The result is text. ``d.report().to_pdf("report.pdf")`` writes the full version for printing.
        """
        from .report import build

        o = self._cached("overview", lambda: profiling.overview(self._ds.current))
        text = build(self._ds, o, self._issues(), self.target)
        self._say(text)
        if path is not None:
            Path(path).expanduser().write_text(text + "\n", encoding="utf-8")
        return text

    # ---------------------------------------------------------------- time
    def _axis(self, time: str | None, by: str | None) -> tuple[str, str | None]:
        df = self._ds.current
        times = profiling.find_time_columns(df)
        if time is None and not times:
            raise OperationError("No column looks like a date. Name it with time=, or convert it first.")
        ops._need(df, [c for c in (time, by) if c] or list(df.columns[:1]))
        entities = profiling.find_entity_columns(df)
        return time or times[0], by or (entities[0] if entities else None)

    def time(self, time: str | None = None, by: str | None = None) -> temporal.TimeReport:
        """Print the frequency, order and gaps of the time axis and return the full report."""
        time, by = self._axis(time, by)
        r = temporal.analyze(self._ds.current, time, by)
        if r.start is None:
            raise OperationError(f"No value in '{time}' could be read as a date.")
        ordered = r.sorted_within if by else r.sorted_overall
        repeats = r.duplicate_keys if by else r.repeated
        self._say(f"{time}: {r.start} to {r.end}, {r.unique:,} distinct timestamps, {r.frequency}\n"
                  f"{'In' if ordered else 'NOT in'} time order{f' within each {by}' if by else ''}\n"
                  f"{repeats:,} rows repeat {f'a ({by}, {time}) pair' if by else 'a timestamp'}\n"
                  f"{len(r.unexplained):,} unexplained gaps, {len(r.gaps) - len(r.unexplained):,} explained by holidays or session breaks")
        return r

    def gaps(self, time: str | None = None, explained: bool = False) -> pd.DataFrame:
        """Missing intervals. ``explained=True`` includes holidays and session breaks."""
        report = temporal.analyze(self._ds.current, self._axis(time, None)[0])
        return (report.gaps if explained else report.unexplained).reset_index(drop=True)

    def coverage(self, by: str | None = None, time: str | None = None) -> pd.DataFrame:
        """Rows, first and last date and missing timestamps of each identifier."""
        time, by = self._axis(time, by)
        if by is None:
            raise OperationError("No identifier column was recognised. Name it with by=.")
        return temporal.coverage(self._ds.current, time, by)

    def days(self, by: str | None = None, date: str | None = None) -> pd.DataFrame:
        """How many dates each identifier has and which ones it lacks, the least complete first.

        Works with dates and with day numbers such as date_id.
        """
        df = self._ds.current
        ops._need(df, [c for c in (by, date) if c] or list(df.columns[:1]))
        times = [date] if date else profiling.find_time_columns(df)
        found = [(by, date)] if by and date else temporal.find_panels(df, times, [by] if by else profiling.find_entity_columns(df), limit=1)
        if not found:
            raise OperationError("No table of identifiers by date was recognised. Name both: d.days(by=\"stock_id\", date=\"date_id\").")
        panel = found[0]
        table, total = temporal.days_table(df, *panel)
        short = int((table["missing"] > 0).sum())
        self._say(f"{total:,} dates in '{panel[1]}'. " + (f"{short:,} of {len(table):,} '{panel[0]}' values {'lacks' if short == 1 else 'lack'} some of them." if short else
                                                          f"All {len(table):,} '{panel[0]}' values have them all."))
        return table

    # ---------------------------------------------------------------- plot
    def plot(self, x: str, y: str | None = None, kind: str | None = None, color: str | None = None, where: str | None = None,
             log_x: bool = False, log_y: bool = False, indexed: bool = False, static: bool = False) -> go.Figure | Figure:
        """Interactive Plotly chart, or matplotlib with ``static=True`` or without Plotly.

        ``kind`` is chosen from the columns unless given.

        Kinds: line, scatter, hist, density, box, bar, heatmap. ``where`` filters the
        rows for this chart only; ``indexed`` starts every line at 100. For a box plot,
        ``x`` is the value and ``color`` the grouping column.
        """
        from . import basic, plots

        df = self._ds.current
        ops._need(df, [c for c in (x, y, color) if c])
        plain = self._static(static)
        if where:
            df = ops.query(df, where).df
        numeric = profiling.columns_of(df, profiling.NUMERIC)
        times = profiling.find_time_columns(df)
        if kind is None:
            if y is not None:
                kind = "line" if x in times else "scatter"
            else:
                kind = "time" if x in times else "hist" if x in numeric else "bar"
        if kind in ("line", "scatter", "heatmap") and y is None:
            raise OperationError(f"A {kind} chart needs x and y.")
        if (kind in ("hist", "density", "box") and x not in numeric) or (kind == "line" and y not in numeric):
            raise OperationError(f"'{y if kind == 'line' else x}' is not numeric. Convert it first, for example with d.clean().")
        if plain and kind in ("line", "scatter", "hist", "density", "box", "bar", "heatmap", "time"):
            return {
                "line": lambda: basic.line(df, x, y, color, log_y, indexed), "scatter": lambda: basic.scatter(df, x, y, color, log_x, log_y),
                "hist": lambda: basic.histogram(df, x, log_x, log_y, color), "density": lambda: basic.density(df, x, color, log_x),
                "box": lambda: basic.box(df, x, color, log_y), "bar": lambda: basic.bar(df, x, y, "mean" if y else "count", log_y),
                "heatmap": lambda: basic.heatmap(df, x, y),
                "time": lambda: basic.rows_over_time(temporal.counts_over_time(as_datetime(df[x])), x),
            }[kind]()
        if kind == "line":
            return plots.line(df, x, y, color, log_y, indexed)
        if kind == "scatter":
            return plots.scatter(df, x, y, color, log_x, log_y)
        if kind == "hist":
            return plots.histogram(df, x, None, log_x, log_y, color)
        if kind == "density":
            return plots.distribution(df, x, color, log_x)
        if kind == "box":
            return plots.box(df, x, color, log_y)
        if kind == "bar":
            return plots.bar(df, x, y, "mean" if y else "count", log=log_y)
        if kind == "heatmap":
            both = x in numeric and y in numeric
            return plots.density_heatmap(df, x, y) if both else plots.category_heatmap(df, x, y)
        if kind == "time":
            return plots.rows_over_time(temporal.counts_over_time(as_datetime(df[x])), x)
        raise OperationError(f"Unknown kind {kind!r}. Use line, scatter, hist, density, box, bar or heatmap.")

    def _static(self, wanted: bool = False) -> bool:
        """Draw with matplotlib? Says so once when Plotly is not installed."""
        if wanted or _has("plotly"):
            return wanted
        if not self._told:
            self._say("Plotly is not installed, so charts are drawn with matplotlib.")
            self._told = True
        return True

    def charts(self, show: bool = True, static: bool = False) -> list[go.Figure | Figure]:
        """A suggested set of charts. ``show=False`` only returns the figures."""
        from . import plots

        if self._static(static):
            figures = plots.auto_basic(self._ds.current)
            if show and _in_notebook():
                from IPython.display import display

                for figure in figures:
                    display(figure)
                return []
            return figures
        items = plots.auto_plots(self._ds.current)
        if show:
            for item in items:
                self._say(f"{item.title}: {item.why}")
                item.figure.show()
            return []
        return [i.figure for i in items]

    def correlation(self, columns: list[str] | None = None, method: str = "spearman", static: bool = False) -> go.Figure | Figure:
        """Correlation heatmap of the numeric columns."""
        from . import basic, plots

        chosen = ops._need(self._ds.current, columns) if columns else None
        return (basic if self._static(static) else plots).correlation(self._ds.current, chosen, method)

    def missing(self, view: str = "matrix") -> Figure | None:
        """missingno chart: matrix, bar, heatmap or dendrogram. ``"days"`` maps which identifier has which date."""
        if view.lower() == "days":
            from . import basic

            df = self._ds.current
            found = temporal.find_panels(df, profiling.find_time_columns(df), profiling.find_entity_columns(df), limit=1)
            if not found:
                raise OperationError("No table of identifiers by date was recognised. d.days(by=..., date=...) counts the days of any two columns.")
            from .fixes import days_chart

            self._say("Code for this chart:\n\n" + days_chart(*found[0], number=found[0][1] not in profiling.find_time_columns(df)))
            return basic.days_map(df, *found[0])
        import matplotlib.pyplot as plt

        from . import static

        name = view.capitalize()
        if name not in static.MISSINGNO_VIEWS:
            raise OperationError(f"Unknown view {view!r}. Use {', '.join(v.lower() for v in static.MISSINGNO_VIEWS)}.")
        if not _has("missingno"):
            return self._basic_missing(name)
        fig, note = static.missing_figure(self._ds.current, name)
        if note:
            self._say(note)
        if fig is not None:
            plt.close(fig)  # Jupyter draws the returned figure; leaving it open would draw it twice
        return fig

    def _basic_missing(self, name: str) -> Figure | None:
        """The matplotlib versions of the missingno charts."""
        from . import basic

        if name == "Dendrogram":
            raise OperationError("The dendrogram needs the missingno library. Run: pip install missingno. Without it, use matrix, bar or heatmap.")
        share = self._ds.current.isna().mean()
        if not share.gt(0).any() or name == "Heatmap" and share.between(0, 1, inclusive="neither").sum() < 2:
            self._say("There is nothing to draw: too few missing values.")
            return None
        self._say("missingno is not installed, so this is drawn with matplotlib.")
        return basic.missing(self._ds.current, name)

    def auc(self) -> pd.DataFrame:
        """How well each column alone separates the 0/1 target: 0.5 is chance, 1 or 0 is perfect."""
        from .leaks import single_auc
        from .structure import non_data_rows

        if self.target is None:
            raise OperationError("Name the target first: qde.explore(df, target=\"column\").")
        df = self._ds.current
        ops._need(df, self.target)
        _, extra = non_data_rows(df)
        return single_auc(df[[i not in set(extra.tolist()) for i in range(len(df))]] if len(extra) else df, self.target)

    def leaks(self, target: str | None = None, time: str | None = None, by: str | None = None) -> pd.DataFrame:
        """Features worth checking before you predict ``target``: near copies, future values, very high correlation.

        ``time`` is needed to look for future values; the first date column is used if there is one.
        It lists things to check, not proven problems.
        """
        from .leaks import check_leaks

        target = target or self.target
        if target is None:
            raise OperationError("Name the target: d.leaks(\"column\").")
        df = self._ds.current
        ops._need(df, [c for c in (target, time, by) if c])
        times = [t for t in profiling.find_time_columns(df) if t != target]
        used = time or (times[0] if times else None)
        entities = [e for e in profiling.find_entity_columns(df) if e not in (target, used)]
        by = by or (entities[0] if entities else None)
        out = check_leaks(df, target, used, by if used else None)
        self._say(f"Compared with {target}" + (f", in {used} order" + (f" within each {by}" if by else "") if used else
                                               ". No date column, so future values were not looked for") + ".")
        for _, row in out.iterrows():
            self._say(f"Check this: {row['feature']}. {row['finding'].capitalize()}.")
        if out.empty:
            self._say("Nothing stood out. That does not prove that nothing is leaking: combinations of columns and wrong dates are not covered.")
        return out

    # ---------------------------------------------------------------- clean
    def safe_steps(self) -> pd.DataFrame:
        """The fixes that :meth:`clean` would apply, without applying them."""
        steps = self._cached("safe", lambda: cleaning.plan_safe_steps(self._ds.current))
        return pd.DataFrame([{"step": s.title, "column": s.column, "values": s.count, "detail": s.detail.replace("`", "")}
                             for s in steps], columns=["step", "column", "values", "detail"])

    def clean(self) -> Explorer:
        """Apply the safe fixes: spaces, capitals, obvious types, justified duplicates. Nothing is guessed."""
        steps = self._cached("safe", lambda: cleaning.plan_safe_steps(self._ds.current))
        if not steps:
            self._say("Nothing to clean without a decision.")
        for result in cleaning.run_safe_steps(self._ds.current, steps):
            self._apply(result, "Safe")
        return self

    def replace(self, column: str, mapping: dict[Any, Any]) -> Explorer:
        """Replace whole values, e.g. ``{-999: None}``. ``None`` means missing."""
        return self._apply(ops.replace_values(self._ds.current, column, mapping))

    def fill(self, columns: str | list[str], method: str = "forward fill", value: Any = None, by: str | None = None,
             order: str | None = None) -> Explorer:
        """Fill missing values: forward fill, backward fill, median, mean, most common, fixed value or interpolate."""
        return self._apply(ops.fill_missing(self._ds.current, _list(columns), "fixed value" if value is not None else method,
                                            value, by, order))

    def drop_missing(self, columns: str | list[str] | None = None, how: str = "any") -> Explorer:
        """Remove rows with missing values in ``columns`` (all columns by default)."""
        return self._apply(ops.drop_missing(self._ds.current, _list(columns) or self.columns, how))

    def drop_duplicates(self, columns: str | list[str] | None = None, keep: str = "first") -> Explorer:
        return self._apply(ops.drop_duplicates(self._ds.current, _list(columns) or None, keep))

    def convert(self, column: str, to: str, dayfirst: bool | None = None) -> Explorer:
        """Convert to number, integer, datetime, text, category or boolean."""
        return self._apply(ops.convert_type(self._ds.current, column, to, dayfirst))

    def outliers(self, column: str, action: str = "flag", by: str | None = None, k: float = 3.0) -> Explorer:
        """'flag', 'set missing' or 'cap' values more than ``k`` interquartile ranges out."""
        return self._apply(ops.handle_outliers(self._ds.current, column, action, by, k))

    def fix_units(self, column: str, rows: list[int] | None = None) -> Explorer:
        """Divide the values reported as unit errors by their likely factor. ``rows`` limits it to some row numbers."""
        ops._need(self._ds.current, column)
        found = next((i for i in self._issues() if i.check == "Unit errors" and i.columns == [column]), None)
        factors = {k: f for k, f in (found.meta["factors"] if found else {}).items() if rows is None or k in set(rows)}
        return self._apply(ops.scale_values(self._ds.current, column, factors))

    # ---------------------------------------------------------------- shape
    def filter(self, expression: str) -> Explorer:
        """Keep rows that match, e.g. ``close > 100 and ticker == "ALFA"``."""
        return self._apply(ops.query(self._ds.current, expression))

    def remove(self, expression: str) -> Explorer:
        """Remove rows that match. Rows where the test cannot be made are kept."""
        df = self._ds.current
        if not df.index.is_unique:
            raise OperationError("Row labels repeat; use qde.explore(d.df.reset_index(drop=True)) first.")
        hit = ops.query(df, expression).df.index
        code = f"df = df.drop(index=df.query({expression!r}, engine='python').index)"
        return self._apply(OpResult(df.drop(index=hit), f"Removed {len(hit):,} rows where {expression}.", code))

    def drop_rows(self, rows: list[int]) -> Explorer:
        """Remove rows by the row numbers shown on the left."""
        return self._apply(ops.drop_rows(self._ds.current, list(rows)))

    def sort(self, by: str | list[str], ascending: bool | list[bool] = True) -> Explorer:
        return self._apply(ops.sort_rows(self._ds.current, _list(by), ascending))

    def select(self, columns: str | list[str]) -> Explorer:
        return self._apply(ops.select_columns(self._ds.current, _list(columns)))

    def drop(self, columns: str | list[str]) -> Explorer:
        return self._apply(ops.drop_columns(self._ds.current, _list(columns)))

    def rename(self, mapping: dict[str, str]) -> Explorer:
        return self._apply(ops.rename_columns(self._ds.current, mapping))

    def create(self, name: str, expression: str) -> Explorer:
        """New column from an expression, e.g. ``d.create("range", "(high - low) / close")``."""
        return self._apply(ops.create_column(self._ds.current, name, expression))

    def transform(self, column: str, how: str, by: str | None = None, order: str | None = None, name: str | None = None) -> Explorer:
        """Add a transformed copy, e.g. '% change from previous', 'rank', 'natural log', 'z-score', 'month'."""
        return self._apply(ops.transform(self._ds.current, column, how, by, order, name))

    # ---------------------------------------------------------------- results as DataFrames
    def _result(self, result: OpResult) -> pd.DataFrame:
        self._say(result.message)
        return result.df

    def group(self, by: str | list[str], values: str | list[str] | None = None, funcs: str | list[str] = "mean",
              period: str | None = None) -> pd.DataFrame:
        """Group and aggregate. ``period`` (D, W, M, Q, Y) buckets the date column in ``by``."""
        keys = _list(by)
        df = self._ds.current
        time = next((t for t in profiling.find_time_columns(df) if t in keys), None) if period else None
        if period and time is None:
            raise OperationError("period= needs a date column in by=.")
        return self._result(ops.group_aggregate(df, keys, _list(values), _list(funcs), period, time))

    def transpose(self, names: str | None = None) -> Explorer:
        """Swap rows and columns into a new explorer. The column ``names`` (the first by default) becomes the header."""
        df = self._ds.current
        names = names or self.columns[0]
        ops._need(df, names)
        labels = df[names].astype(str)
        if labels.duplicated().any():
            raise OperationError(f"'{names}' repeats values, so they cannot become column names.")
        out = df.drop(columns=names).T
        out.columns = labels.tolist()
        out = out.infer_objects().reset_index(names="field" if "field" not in out.columns else "row_name")
        return Explorer(loading._tidy(out, []), f"{self.name} transposed", quiet=self.quiet)

    def pivot(self, index: str | list[str], columns: str, values: str, func: str = "mean") -> pd.DataFrame:
        return self._result(ops.pivot(self._ds.current, _list(index), columns, values, func))

    def unpivot(self, ids: str | list[str], values: str | list[str]) -> pd.DataFrame:
        return self._result(ops.unpivot(self._ds.current, _list(ids), _list(values)))

    # ---------------------------------------------------------------- combine
    def merge(self, other: Explorer | pd.DataFrame, on: str | list[str] | None = None, how: str = "left",
              left_on: str | list[str] | None = None, right_on: str | list[str] | None = None,
              allow_many_to_many: bool = False) -> Explorer:
        """Join with another dataset into a new explorer. Prints the checks first and refuses many-to-many by default."""
        left, right = self._ds.current, _frame(other)
        a, b = _keys(left, right, on, left_on, right_on)
        check = combine.check_merge(left, right, a, b)
        if check.relation == "many-to-many" and not allow_many_to_many:
            raise OperationError(f"{check.warnings[0]} The {how} join would give {check.rows.get(how, 0):,} rows from {len(left):,}. "
                                 "Fix the key, or pass allow_many_to_many=True.")
        for warning in check.warnings:
            self._say(f"Note: {warning}")
        result = combine.merge(left, right, a, b, how)
        self._say(result.message)
        return Explorer(result.df, f"{self.name} merged", quiet=self.quiet)

    # ---------------------------------------------------------------- keep
    def undo(self) -> Explorer:
        entry = self._ds.undo()
        self._say(f"Undone: {entry.action}" if entry else "Nothing to undo.")
        return self

    def reset(self) -> Explorer:
        """Back to the data as loaded."""
        self._ds.reset()
        self._say("Back to the original data.")
        return self

    def save(self, path: str | Path) -> Path:
        """Write the current data as .csv, .parquet or .xlsx."""
        path = Path(path).expanduser()
        makers = {".csv": loading.to_csv_bytes, ".parquet": loading.to_parquet_bytes, ".xlsx": loading.to_excel_bytes}
        if path.suffix.lower() not in makers:
            raise OperationError("Use a name ending in .csv, .parquet or .xlsx.")
        path.write_bytes(makers[path.suffix.lower()](self._ds.current))
        self._say(f"Saved {len(self):,} rows to {path}.")
        return path

    def script(self, path: str | Path | None = None, plain: bool = False) -> str:
        """Python code that repeats every change; also written to ``path`` if given.

        ``plain=True`` uses only pandas and numpy, so it runs where qde is not installed.
        """
        text = self._ds.plain_script(self._path) if plain else self._ds.script()
        if not plain and self._load_code:
            text = text.replace('df = load_file("INPUT_FILE")[0].df', self._load_code)
        if path is not None:
            Path(path).expanduser().write_text(text, encoding="utf-8")
        return text


def _in_notebook() -> bool:
    import sys

    shell = sys.modules.get("IPython")
    return shell is not None and getattr(shell.get_ipython(), "kernel", None) is not None


# --------------------------------------------------------------------------- several datasets
def _keys(left: pd.DataFrame, right: pd.DataFrame, on: Any, left_on: Any, right_on: Any) -> tuple[list[str], list[str]]:
    if on is not None and (left_on is not None or right_on is not None):
        raise OperationError("Use either on=, or left_on= with right_on=.")
    a, b = _list(on if on is not None else left_on), _list(on if on is not None else right_on)
    if not a or not b:
        found = combine.join_key_candidates(left, right)
        hint = f" Best candidate: {found.loc[0, 'left column']} = {found.loc[0, 'right column']}." if len(found) else ""
        raise OperationError(f"Name the key with on=, or left_on= and right_on=.{hint}")
    return ops._need(left, a), ops._need(right, b)


def check_merge(left: Explorer | pd.DataFrame, right: Explorer | pd.DataFrame, on: str | list[str] | None = None,
                left_on: str | list[str] | None = None, right_on: str | list[str] | None = None) -> combine.MergeCheck:
    """Print the relation, the exact row count of every join and any warnings, without joining."""
    a, b = _frame(left), _frame(right)
    check = combine.check_merge(a, b, *_keys(a, b, on, left_on, right_on))
    print(f"{check.relation}: {len(a):,} left rows, {len(b):,} right rows")
    if check.rows:
        print("Rows after joining: " + ", ".join(f"{k} {v:,}" for k, v in check.rows.items()))
    for warning in check.warnings:
        print(f"Warning: {warning}")
    return check


def concat(tables: dict[str, Explorer | pd.DataFrame], add_source: bool = True) -> Explorer:
    """Stack named datasets on top of each other."""
    result = combine.concat({k: _frame(v) for k, v in tables.items()}, add_source)
    print(result.message)
    return Explorer(result.df, "stacked")


def schemas(tables: dict[str, Explorer | pd.DataFrame]) -> pd.DataFrame:
    """Compare column names and types across datasets."""
    return combine.schema_comparison({k: _frame(v) for k, v in tables.items()})


def compare(left: Explorer | pd.DataFrame, right: Explorer | pd.DataFrame, on: str | list[str]) -> combine.DatasetDiff:
    """Rows in only one dataset, and values that differ: ``.only_left``, ``.only_right``, ``.changes``, ``.by_column``."""
    a, b = _frame(left), _frame(right)
    diff = combine.compare_datasets(a, b, _keys(a, b, on, None, None)[0])
    print(f"{diff.compared:,} matched rows, {len(diff.only_left):,} only left, {len(diff.only_right):,} only right, "
          f"{int(diff.by_column['different values'].sum()) if len(diff.by_column) else 0:,} different values")
    return diff
