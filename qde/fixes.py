"""Plain pandas code to start from, for every finding.

Lines that run are fixes with one sensible reading. Everything that needs a decision is
written as a comment, one option per line, so running a whole script never makes a choice
for the user. No line depends on its indentation, because PDF viewers lose it when copying.
Values from the data only ever appear as quoted literals.
"""

from __future__ import annotations

import re
import textwrap

import numpy as np
import pandas as pd

from . import plain
from .parsing import holds_lists, infer_text_type, is_text, parse_numeric
from .profiling import find_entity_columns, find_time_columns
from .quality import FIX, KNOW, Issue

LINE = 104  # longest line of code; it fits across an A4 page
MAX_PARTS, MAX_NAMES = 40, 100

HEADER = """\
import numpy as np
import pandas as pd"""

#: Order in a script: rows that are not data first, whole rows and columns last, because other lines still name them.
STAGE = {"Summary rows": 0, "Blank rows": 0, "Placeholder for missing": 1, "Invalid data type": 2, "Inconsistent date formats": 2,
         "Ambiguous dates": 2, "Mixed time zones": 2, "Inconsistent formatting": 3, "Unexpected categories": 3, "Unit errors": 4, "Date and time apart": 3,
         "Impossible values": 4, "Duplicate rows": 6, "Copies hidden by an identifier": 6, "Duplicate identifiers": 6,
         "Empty columns": 7, "Duplicated columns": 7, "Potentially duplicated columns": 7, "Constant columns": 7, "Saved row numbers": 7}


# ------------------------------------------------------------------------------ writing
def lit(value: object) -> str:
    """A value as Python source, without numpy's own way of writing it."""
    if isinstance(value, dict):
        return "{" + ", ".join(f"{lit(k)}: {lit(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, np.ndarray, pd.Index)):
        return "[" + ", ".join(map(lit, value)) + "]"
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value == round(value) and abs(value) < 1e15:
        value = int(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return f"pd.Timestamp({str(value)!r})"
    return repr(value)


def option(line: str, note: str = "") -> str:
    """A line the user can switch on by removing the '# '."""
    return "\n".join(part if part.startswith("# ") else "# " + part for part in _fold(line, note, LINE - 2))


def run(line: str, note: str = "") -> str:
    return "\n".join(_fold(line, note, LINE))


def _fold(line: str, note: str, limit: int) -> list[str]:
    """Break a long statement after commas inside brackets, where Python allows it."""
    if note and len(line) + len(note) + 4 <= limit:
        return [f"{line}  # {note}"]
    out = [f"# {note}:"] if note else []
    inside = 0  # brackets still open from the lines before
    while len(line) > limit:
        at, depth, quote, k, left = 0, inside, "", 0, 0
        while k < min(len(line), limit):
            c = line[k]
            if quote:
                k += c == "\\"
                quote = "" if c == quote else quote
            elif c in "'\"":
                quote = c
            elif c == "#":
                break
            else:
                depth += (c in "([{") - (c in ")]}")
                if depth and (c == "," or c in "([{" and k > 40):
                    at, left = k + 1, depth
            k += 1
        if not at:
            break  # one very long text: it stays whole, so that the code stays valid
        out.append(line[:at].rstrip())
        line, inside = "    " + line[at:].lstrip(), left
    return [*out, line]


def _tidy(code: str) -> str:
    """Fold the lines of code that was written elsewhere."""
    out = []
    for line in code.split("\n"):
        if len(line) <= LINE:
            out.append(line)
        elif line.startswith("# "):
            out += ["# " + part for part in _fold(line[2:], "", LINE - 2)] if "df[" in line or "pd." in line else [line]
        else:
            out += _fold(line, "", LINE)
    return "\n".join(out)


def _names(columns: list) -> str:
    return lit(list(columns)[:MAX_NAMES])


# ------------------------------------------------------------------------------ one finding
def attach(issues: list[Issue], df: pd.DataFrame, target: str | None = None) -> list[Issue]:
    """Fill in ``issue.code``. A snippet that cannot be written never costs the finding."""
    if not issues:
        return issues
    times, entities = find_time_columns(df), find_entity_columns(df)
    for issue in issues:
        try:
            issue.code = _tidy(_write(issue, df, times, entities, target))
        except Exception as exc:
            issue.code = f"# No code could be prepared for this finding ({type(exc).__name__}). See the advice in words."
    done: dict[object, int] = {}
    for n, issue in in_order(issues):  # a column with two findings is converted once
        if STAGE.get(issue.check) != 2 or len(issue.columns) != 1 or all(line.startswith("#") for line in issue.code.split("\n")):
            continue
        if issue.columns[0] in done:
            issue.code = f"# The code of [{done[issue.columns[0]]}] converts this column and solves this too."
        else:
            done[issue.columns[0]] = n
    return issues


def _write(issue: Issue, df: pd.DataFrame, times: list[str], entities: list[str], target: str | None) -> str:
    parts = issue.meta.get("parts")
    if parts and issue.check != "Outliers":
        out = "\n".join(_write(p, df, times, entities, target) for p in parts[:MAX_PARTS])
        rest = len(parts) - MAX_PARTS
        return out + (f"\n# {rest:,} more columns need the same lines with their own names: d.issues() lists them." if rest > 0 else "")
    writer = _WRITERS.get(issue.check)
    return writer(issue, df, times, entities, target) if writer else ""


def _missing(i: Issue, df: pd.DataFrame, times: list[str], entities: list[str], target: str | None) -> str:
    cols, share = i.columns, df[i.columns].isna().mean()
    number = next((c for c in cols if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) and share[c] < 0.5), None)
    word = next((c for c in cols if is_text(df[c]) and infer_text_type(df[c]) is None and share[c] < 0.5), None)
    first, mostly = cols[0], [c for c in cols if share[c] > 0.5]
    out = [run(f"cols = {_names(cols)}"), run("print(df[cols].isna().mean().sort_values(ascending=False))", "share missing"),
           "# Choose per column, and change the name:", option(f"df = df.dropna(subset=[{lit(cols[-1])}])", "drop the rows"),
           option(f"df[{lit(str(first) + '_missing')}] = df[{lit(first)}].isna()", "keep the fact that it was missing")]
    if number is not None:
        out.append(option(f"df[{lit(number)}] = df[{lit(number)}].fillna(df[{lit(number)}].median())", "for a model: median of the training rows only"))
    if word is not None:
        out.append(option(f"df[{lit(word)}] = df[{lit(word)}].astype(object).fillna('unknown')", "missing as its own category"))
    if number is not None and times and entities and entities[0] != number:
        out.append(option(f"df[{lit(number)}] = df.sort_values({lit(times[0])}).groupby({lit(entities[0])})[{lit(number)}].ffill()",
                          f"last known value of the same {lit(entities[0])}"))
    reasons = i.meta.get("reasons", {})
    for c, (words, where) in reasons.items():
        rule = f"# {lit(c)} is missing exactly when {' '.join(words.replace('`', '').split())}: that is a rule, not lost data. Do not fill it with an average."
        out.insert(2, "\n".join(textwrap.wrap(rule, LINE, subsequent_indent="# ", break_long_words=False, break_on_hyphens=False)))
        out.append(option(f"df[{lit('has_' + str(c))}] = (~({where})).astype(int)", "tells a model whether it can exist"))
    mostly = [c for c in mostly if c not in reasons]
    if mostly:
        out.append(option(f"df = df.drop(columns={_names(mostly)})", "more than half missing"))
    return "\n".join(out)


def _placeholder(i: Issue, df: pd.DataFrame, *_: object) -> str:
    c, values = lit(i.columns[0]), i.meta["values"]
    line = f"df[{c}] = df[{c}].mask(df[{c}].isin({lit(values)}))"
    if i.priority == FIX:
        return run(line, "these become missing")
    return "\n".join([run(f"print(df[df[{c}].isin({lit(values)})].head(20))"), option(line, "only if it means unknown")])


def _not_data(i: Issue, df: pd.DataFrame, *_: object) -> str:
    c, labels = i.columns[0], df.index[i.rows].tolist()
    if df.index.is_unique and len(labels) <= 20:
        return run(f"df = df.drop(index={lit(labels)})", "footers or totals")
    return run(f"df = df[~df[{lit(c)}].isin({lit(df[c].iloc[i.rows].unique().tolist())})]", "footers or totals")


def _duplicates(i: Issue, df: pd.DataFrame, *_: object) -> str:
    if any(holds_lists(df[c]) for c in df.columns):  # lists cannot be compared directly
        look, drop = "df.astype(str).duplicated(keep=False)", "df = df[~df.astype(str).duplicated()]"
    else:
        look, drop = "df.duplicated(keep=False)", "df = df.drop_duplicates()"
    if i.meta.get("justified"):
        return run(drop, "keeps the first copy")
    return "\n".join([run(f"print(df[{look}].head(20))"), option(drop, "only if repeats cannot be real")])


def _hidden(i: Issue, df: pd.DataFrame, *_: object) -> str:
    return "\n".join([run(f"rest = df.columns.difference({_names(i.meta['ignored'])}, sort=False).tolist()"),
                      run("print(df[df.duplicated(rest, keep=False)].sort_values(rest[:3]).head(20))", "compare the pairs"),
                      option("df = df.drop_duplicates(rest)", "only if they are the same event loaded twice")])


def _ids(i: Issue, *_: object) -> str:
    key = lit(i.meta["key"])
    return "\n".join([run(f"key = {key}"),
                      run("again = df.duplicated(key, keep=False) & df[key].notna().all(axis=1)"),
                      run("print(df[again].sort_values(key).head(20))", "compare the conflicting rows"),
                      option("df = df[~(df.duplicated(key, keep='last') & df[key].notna().all(axis=1))]", "keep the last of each")])


def _groups(i: Issue, *_: object) -> str:
    k = lit(i.meta["key"][0])
    return "\n".join(["# Nothing to clean. To split without putting one group on both sides:",
                      option(f"groups = df[{k}].drop_duplicates().sample(frac=1, random_state=0)"),
                      option(f"test = df[df[{k}].isin(groups.iloc[:len(groups) // 5])]"),
                      option("train = df.drop(index=test.index)")])


def _units(i: Issue, *_: object) -> str:
    c, factors = lit(i.columns[0]), i.meta["factors"]
    more = f"# The first 100 of {len(factors):,}: d.fix_units({c}) corrects all.\n" if len(factors) > 100 else ""
    shown = dict(list(factors.items())[:100])
    return more + "\n".join([run(f"factor = pd.Series({lit(shown)})", "row: how many times too large"),
                             run(f"print(df.loc[factor.index, [{c}]].assign(corrected=df[{c}] / factor))"),
                             option(f"df[{c}] = df[{c}].astype('float64') / factor.reindex(df.index).fillna(1)", "if you agree")])


def _type(i: Issue, df: pd.DataFrame, *_: object) -> str:
    col, to = i.columns[0], i.meta.get("to")
    s, c = df[col], lit(col)
    bad = f"print(df.loc[{lit(df.index[i.rows[:20]].tolist())}, [{c}]])" if len(i.rows) and df.index.is_unique else ""
    if to == "datetime":
        code = i.meta.get("code") or plain.dates(s)
    elif to == "numeric":
        code = plain.numbers(s, parse_numeric(s).values)
    elif to == "boolean":
        code = plain.booleans(s, pd.Series(dtype="boolean"))
    else:
        code = f"df[{c}] = df[{c}].astype('string')"
    lines = [run(bad, "the values that cannot be read")] if bad and to in ("numeric", "datetime") else []
    if i.priority != FIX and to != "boolean":  # an identifier, or a code with leading zeros
        return "\n".join(["# Only if you need it as another type:", *map(option, code.split("\n"))])
    return "\n".join([*lines, code])


def _date_formats(i: Issue, df: pd.DataFrame, *_: object) -> str:
    return i.meta.get("code") or f"# Choose day first or month first, as in the finding 'Ambiguous dates' for {lit(i.columns[0])}."


def _zones(i: Issue, df: pd.DataFrame, *_: object) -> str:
    return plain.dates(df[i.columns[0]])


def _impossible(i: Issue, df: pd.DataFrame, *_: object) -> str:
    where, cols = i.meta["where"], i.columns
    if i.meta.get("rule") == "infinite":
        c = lit(cols[0])
        return run(f"df[{c}] = df[{c}].replace([np.inf, -np.inf], np.nan)", "infinite becomes missing")
    out = [run(f"wrong = {where}"), run(f"print(df.loc[wrong, {_names(cols)}].head(20))")]
    if i.meta.get("swapped"):
        out.append(option(f"df = df.rename(columns={lit({cols[0]: cols[1], cols[1]: cols[0]})})", "if the two names are swapped"))
    out.append(option(f"df[{_names(cols)}] = df[{_names(cols)}].mask(wrong)", "set to missing"))
    out.append(option("df = df[~wrong]", "or drop the rows"))
    return "\n".join(out)


def _outliers(i: Issue, df: pd.DataFrame, *_: object) -> str:
    cols = i.columns[:MAX_NAMES]
    if i.priority == KNOW:  # a skewed column: nothing is wrong with it
        c, positive = lit(cols[0]), (df[cols[0]].dropna() >= 0).all()
        return "\n".join([run(f"print(df[{_names(cols)}].describe(percentiles=[0.01, 0.5, 0.99]))"),
                          option(f"df[{lit('log_' + str(cols[0]))}] = np.log1p(df[{c}])", "a log scale for a long tail") if positive else
                          "# Keep these values. Medians and ranks are not affected by them."])
    entity = i.meta.get("entity") or next((p.meta.get("entity") for p in i.meta.get("parts", [])), None)
    source = f"df.groupby({lit(entity)})[cols].transform" if entity else "df[cols].quantile"
    q1, q3 = (f"{source}('quantile', {q})" if entity else f"{source}({q})" for q in (0.25, 0.75))
    name = lit(cols[0])
    out = [run(f"cols = {_names(cols)}"), run(f"q1, q3 = {q1}, {q3}"),
           run("low, high = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)"), run("far = (df[cols] < low) | (df[cols] > high)"),
           run("print(far.sum())", "how many per column"), run(f"print(df[far[{name}]].head(20))"),
           "# These values can be real. Options:", option(f"df[{lit(str(cols[0]) + '_outlier')}] = far[{name}]", "mark them"),
           option("df[cols] = df[cols].clip(low, high" + ("" if entity else ", axis=1") + ")", "limit them; for a model use the limits of the training rows"),
           option("df[cols] = df[cols].mask(far)", "set to missing")]
    if (df[cols[0]].dropna() >= 0).all():
        out.append(option(f"df[{lit('log_' + str(cols[0]))}] = np.log1p(df[{name}])", "a log scale for a long tail"))
    return "\n".join(out)


def _categories(i: Issue, *_: object) -> str:
    c = lit(i.columns[0])
    if "mapping" in i.meta:
        m = lit(i.meta["mapping"])
        return "\n".join([run(f"print(df[{c}].value_counts())"), option(f"df[{c}] = df[{c}].replace({m})", "delete the pairs that are not typos")])
    return "\n".join([run(f"print(df[{c}].value_counts().tail(10))"),
                      option(f"df[{c}] = df[{c}].mask(df[{c}].isin({lit(i.meta['rare'])}), 'rare')", "for a model: one group for all of them")])


def _formatting(i: Issue, df: pd.DataFrame, *_: object) -> str:
    if i.check == "Inconsistent formatting" and "Column names" in i.message:
        return run("df.columns = [' '.join(c.split()) if isinstance(c, str) else c for c in df.columns]", "run this last: the lines above use the old names")
    return plain.tidy_text(df[i.columns[0]], i.meta.get("mapping"))


def _drop(names: list, note: str, certain: bool) -> str:
    return (run if certain else option)(f"df = df.drop(columns={_names(names)}, errors='ignore')", note)


def _constant(i: Issue, *_: object) -> str:
    if i.check == "Almost constant columns":
        c = lit(i.columns[0])
        return "\n".join([run(f"print(df[{c}].value_counts(dropna=False))"), run(f"print(df[df[{c}] != df[{c}].mode()[0]].head(20))", "the exceptions")])
    return _drop(i.columns, "one value only", False)


def _stamp(col: str) -> str:
    """The column as dates, whether or not it was converted before."""
    return f"pd.to_datetime(df[{lit(col)}], errors='coerce')"


def _order(i: Issue, *_: object) -> str:
    by = [c for c in (i.meta.get("entity"), i.columns[0]) if c]
    return option(f"df = df.sort_values({lit(by)}, kind='stable')", "after converting the dates")


def _gaps(i: Issue, *_: object) -> str:
    return "\n".join([run(f"dates = {_stamp(i.columns[0])}.drop_duplicates().sort_values()"),
                      run("print(pd.DataFrame({'from': dates.shift(), 'to': dates, 'gap': dates.diff()}).nlargest(10, 'gap'))"),
                      "# Do not invent rows. Before computing a return, check that the two dates are neighbours."])


def _weekend(i: Issue, *_: object) -> str:
    return "\n".join([run(f"weekend = {_stamp(i.columns[0])}.dt.dayofweek >= 5"), run("print(df[weekend].head(20))"),
                      option("df = df[~weekend]", "only if these rows are wrong")])


def _coverage(i: Issue, *_: object) -> str:
    e, p = lit(i.meta["entity"]), i.meta["period"]
    day = f"df[{lit(p)}]" if i.meta["number"] else f"{_stamp(p)}.dt.normalize()"
    out = [run(f"day = {day}"), run(f"days = day.groupby(df[{e}]).nunique()", "dates that each one has"), run("total = day.nunique()"),
           run("print(total, 'dates in the table;', (days == total).sum(), 'of', len(days), 'have them all')"),
           run("short = days.index[days < total]"), run("print(days[short].sort_values())", "only the incomplete ones"),
           run(f"there = pd.crosstab(day, df[{e}]) > 0", "one row per date, one column for each"),
           run(f"for k in short: print(k, 'lacks', there.index[~there[k]]{'' if i.meta['number'] else '.astype(str)'}.tolist())")]
    if i.meta.get("usual"):
        out += [run(f"rows = df.groupby([df[{e}], day]).size()", "rows of each one on each date"), run(f"print(rows[rows != {i.meta['usual']}])", f"the usual number is {i.meta['usual']}")]
    if i.count:
        out += ["# Choose one. Keeping only the complete ones keeps those that survived, which can make results look too good:",
                option(f"df = df[df[{e}].isin(days.index[days == total])]", "only those with every date"),
                option(f"df = df[df[{e}].isin(days.index[days >= 0.9 * total])]", "only those with at least 90% of the dates"),
                option("df = df[day.isin(there.index[there.all(axis=1)])]", "only the dates that all have")]
    return "\n".join(out)


def days_chart(entity: str, period: str, number: bool) -> str:
    """Matplotlib code for the chart of missing dates, to reuse in a presentation."""
    e, p = lit(entity), lit(period)
    day = f"df[{p}]" if number else f"{_stamp(period)}.dt.normalize()"
    lines = [
        "import matplotlib.pyplot as plt", "import numpy as np", "import pandas as pd", "",
        run(f"day = {day}"), run(f"there = pd.crosstab(df[{e}], day) > 0", "one row for each, one column per date"),
        "lacks = (~there).sum(axis=1).sort_values(ascending=False, kind='stable')",
        run("there, lacks = there.loc[lacks.index].head(40), lacks.head(40)", "the least complete first"), "n, total = there.shape",
        "y, x = np.nonzero(~there.to_numpy())",
        "fig, ax = plt.subplots(figsize=(11, 1.9 + 0.26 * n), layout='constrained')",
        run("ax.barh(range(n), total, height=0.62, color='#dbe2eb')", "the calm bars"),
        run("ax.barh(y, max(1, total / 250), left=x, height=0.62, color='#c8364b')", "the missing dates"),
        "ax.set_yticks(range(n), there.index.astype(str))",
        "ink = ['#c8364b' if k else '#66717f' for k in lacks]",
        "for k in range(n): ax.text(total * 1.015, k, f'{total - lacks.iloc[k]} of {total}', va='center', fontsize=9, color=ink[k])",
        "at = np.arange(0, total, max(total // 6, 1))",
        "ax.set_xticks(at + 0.5, [str(there.columns[k])[:10] for k in at], color='#66717f')",
        f"ax.set(xlim=(0, total), ylim=(n - 0.4, -0.6), xlabel={p})",
        "ax.tick_params(length=0, pad=6)", "ax.spines[:].set_visible(False)",
        f"count = df[{e}].nunique()",
        run("title = f'{(lacks > 0).sum()} of {count} ' + " + lit(str(entity) + " values lack dates"), "write your own conclusion here"),
        "ax.set_title(title, loc='left', fontsize=16, fontweight='bold', color='#1f2a37', pad=30)",
        "ax.text(0, 1, 'Red = missing', transform=ax.transAxes, fontsize=10.5, color='#66717f', va='bottom')",
        run("fig.savefig('missing_dates.png', dpi=300)", "for the slide"),
    ]
    return "\n".join(lines)


def _split_time(i: Issue, df: pd.DataFrame, *_: object) -> str:
    d, t = i.columns
    call = plain.to_datetime_call(df[d]) if is_text(df[d]) else ""
    first = [run(call)] if call and "\n" not in call and ".str" not in call else [run(f"df[{lit(d)}] = {_stamp(d)}")]
    clock = f"df[{lit(t)}].astype('string').str.strip()" + ("" if i.meta["seconds"] else " + ':00'")
    return "\n".join([*first, run(f"df['datetime'] = df[{lit(d)}] + pd.to_timedelta({clock})"), run("print(df['datetime'].describe())")])


def _look_ahead(i: Issue, *_: object) -> str:
    c, p, e = lit(i.columns[0]), i.meta["period"], i.meta["entity"]
    day = f"df[{lit(p)}]" if i.meta["number"] else f"{_stamp(p)}.dt.normalize()"
    out = [run(f"day = {day}"), run(f"who = df[{lit(e)}]" if e else "who = pd.Series(0, index=df.index)"),
           run(f"daily = df.groupby([who, day])[{c}].first()", "its one value per day"), run("print(daily.head())"),
           option(f"df = df.drop(columns=[{c}])", "if it is only known at the end of the day"),
           option("before = daily.groupby(level=0).shift(1)", "or use the value of the day before"),
           option(f"df[{lit('prev_' + str(i.columns[0]))}] = before.reindex(pd.MultiIndex.from_arrays([who, day])).to_numpy()")]
    return "\n".join(out)


def _leak(i: Issue, df: pd.DataFrame, times: object, entities: object, target: str | None) -> str:
    c, t = lit(i.columns[0]), lit(target)
    return "\n".join([run(f"print(df.groupby({t})[{c}].describe())"),
                      option(f"features = df.columns.drop([{t}, {c}]).tolist()", "leave it out of the model if it is recorded after the outcome")])


_WRITERS = {
    "Missing values": _missing, "Placeholder for missing": _placeholder, "Summary rows": _not_data,
    "Blank rows": lambda *_: run("df = df.dropna(how='all')", "rows without any value"),
    "Empty columns": lambda i, *_: _drop(i.columns, "no values at all", True),
    "Duplicate rows": _duplicates, "Copies hidden by an identifier": _hidden, "Duplicate identifiers": _ids, "Rows that belong together": _groups,
    "Unit errors": _units, "Publication delay": lambda i, *_: "\n".join(map(option, i.meta["code"].split("\n"))),
    "Invalid data type": _type, "Inconsistent date formats": _date_formats, "Ambiguous dates": lambda i, *_: i.meta["code"],
    "Mixed time zones": _zones, "Impossible values": _impossible, "Outliers": _outliers, "Unexpected categories": _categories,
    "Inconsistent formatting": _formatting, "Constant columns": _constant, "Almost constant columns": _constant,
    "Saved row numbers": lambda i, *_: _drop(i.columns, "only counts the rows", False),
    "Duplicated columns": lambda i, *_: _drop(i.columns[1:2], f"the same as {lit(i.columns[0])}", True),
    "Potentially duplicated columns": lambda i, *_: _drop(i.columns[1:2], f"follows from {lit(i.columns[0])}", False),
    "Chronological order": _order, "Missing time intervals": _gaps, "Unexpected weekend rows": _weekend,
    "Missing dates by identifier": _coverage, "Possible leak": _leak,
    "Date and time apart": _split_time, "Possible look-ahead": _look_ahead,
}


# ------------------------------------------------------------------------------ all findings
def in_order(issues: list[Issue]) -> list[tuple[int, Issue]]:
    """(number, finding) for the findings with code, in an order in which the code can run."""
    def stage(issue: Issue) -> int:
        return 8 if "Column names" in issue.message and issue.check == "Inconsistent formatting" else STAGE.get(issue.check, 5)

    return sorted([(n, i) for n, i in enumerate(issues) if i.code], key=lambda x: stage(x[1]))


def heading(number: int, issue: Issue) -> str:
    names = ", ".join(re.sub(r"\s+", " ", str(c)) for c in issue.columns[:3]) + (f" and {len(issue.columns) - 3} more" if len(issue.columns) > 3 else "")
    whole = issue.check in ("Duplicate rows", "Blank rows")
    return f"# [{number}] {issue.priority.upper()}: {issue.label}{'' if whole or not names else ' in ' + names}"[:LINE]


def script(issues: list[Issue]) -> str:
    """One script for all findings. Running it unchanged applies only the fixes with one sensible reading."""
    top = ["# Fixes for the findings of qde. df is your table.",
           "# Lines without # run as they are: they have one sensible reading.",
           "# Lines with # are choices: remove the # from the one you want, on all its lines if it has several.", "", HEADER, ""]
    return "\n".join(top + [f"{heading(n, i)}\n{i.code}\n" for n, i in in_order(issues)])
