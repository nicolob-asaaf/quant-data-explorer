# Quantitative Data Explorer

Load an unfamiliar CSV, Excel, Parquet, Feather or JSON file (also zipped) and see at once what it holds, what is wrong with it and how to fix it.
Exploration and cleaning only: no models, features or strategies.

## Start

    pip install -r requirements.txt
    streamlit run app.py

Python 3.8 or newer with pandas 2.0.3 or newer (the web app needs Python 3.10). Data stays on your computer: the app listens on localhost only and Streamlit's usage statistics are off.
Click **Load sample data** to try it on a price panel with planted errors.

## Use it as an import

In a Jupyter cell, with internet access. This tag never changes:

    %pip install "quant-data-explorer[full] @ git+https://github.com/nicolob-asaaf/quant-data-explorer.git@main"

| Install | Brings | You get |
|---|---|---|
| `quant-data-explorer[full] @ …` | also plotly, missingno, seaborn, scipy, openpyxl, pyarrow | interactive charts, missingno, Excel and Parquet |
| `git+https://…git@main` alone | pandas, numpy, matplotlib | everything else; charts are drawn with matplotlib |
| the `qde` folder next to your notebook | nothing | the same, without installing: no internet needed |

```python
import qde

d = qde.load("prices.csv")        # or qde.explore(df) for a DataFrame you already have
d.report()                        # one page: what a row is, what is wrong, what is open, what was not checked
d.report().to_pdf("report.pdf")   # every finding, one plot per flagged column, and the code to fix each one, on A4
d.fixes("fixes.py")               # the same code as a file: plain pandas with your column names
d.issues()                        # every finding, why it matters and what to do; d.rows(3) shows the rows of finding 3
d.clean()                         # only fixes with one sensible reading
d.fix_units("close")              # your decision: correct the unit errors it listed
d.leaks("target", time="date")    # features to check before modelling

d = qde.explore(df, target="y")   # with a 0/1 target, columns that separate it almost alone become findings
d.days()                          # does every stock (store, sensor) have the same dates? which ones are missing?
d.missing("days")                 # the same as a chart for a slide, with its code
d.auc()                           # how well each column alone separates it (0.5 is chance)
d.missing()                       # missingno
d.script("steps.py", plain=True)  # the same steps in plain pandas
clean = d.df                      # a normal DataFrame
```

`qde.help()` lists every command; [CHEATSHEET.md](CHEATSHEET.md) has the ten most useful ones. Methods that change data print what they did, can be chained
and can be undone with `d.undo()`. Your file or DataFrame is never modified. The package makes no network calls and collects nothing.

## What it looks for

Beyond missing values, duplicates, types, dates, impossible values, outliers and categories:

| Finding | Example | What it does not do |
|---|---|---|
| Copies hidden by an identifier | the same 15 rows loaded twice with a new `row_id` | never removes them |
| Rows that belong together | one day seen by two countries: use GroupKFold | |
| Unit errors | a price 100 times its neighbours for one row | corrects only when you call `d.fix_units()` |
| Publication delay | `published_at` two days after `date`, with the `merge_asof` code | |
| `d.leaks(target, time)` | near copies of the target, its future values, gaps that follow it | says "check this", never proves anything |

If one check fails, the others still run and the report names the one that failed.

## When the file is odd

The loader reports every guess it makes, so read its first lines of output.

| The file has | What happens | To override |
|---|---|---|
| titles above the table | they are skipped | `header_row=3` (counted from 0) |
| no column names | columns become `col_0`, `col_1`, … | `header_row=None`, or `0` if the first line does hold names |
| two rows of names (Excel) | they are joined, such as `AAPL_close` | `header_row=0` |
| dates or hundreds of series across the top | the overview suggests turning it | `d.transpose()` or `d.unpivot(...)` |
| the word None or NA | read as missing, with a note, because it can be a real answer | `d.fill("col", value="None")` |
| several sheets | the first is loaded and the others are listed | `sheet="name"` |

It was tested on about 40 different tables, including public credit, battery-storage, order-book, tick and take-home datasets.
Column roles (identifier, time, price) are guessed from names and values. With anonymous names there is less to go on, so name them
yourself: `d.time("col_0", by="col_1")`.

## The first five minutes with a new file

1. **Overview**: read the summary sentences. What does one row represent? Which columns are stored as the wrong type?
2. **Data Quality**: go through the priority *fix* first, then *decide*. Select a row to see the observations, and turn on
   *Show the two rows before and after* to tell a spike from a real move.
3. **Cleaning → Safe automatic**: apply, so dates and numbers have their real types.
4. **Data Explorer → Time**: frequency, unexplained gaps, coverage by identifier.
5. **Visualizations**: suggested charts, then the plot builder.
6. **Cleaning → Suggested / Manual**: make the remaining decisions. **Log & export** gives you the clean file,
   the log, and a Python script that repeats the steps.

Every operation shows a preview and its pandas code before anything changes. **Undo** is in the sidebar.

## How findings are judged

| Verdict | Meaning | Examples |
|---|---|---|
| Likely error | Almost certainly wrong | negative volume, high below low, a price ×100 for one row, -999 |
| Needs review | Wrong or real, you decide | extreme prices, crossed quotes, unexplained gaps, hidden copies |
| Good to know | Valid, but affects the analysis | heavy tails, dates stored as text, constant columns, unsorted rows |

- Outliers lie more than 3 interquartile ranges beyond the quartiles, measured **within each identifier** when there is one.
- Gaps on weekends, overnight and on common US or European holidays are explained, not reported. The holidays are a built-in
  approximation, not an exchange calendar.
- Coverage compares each identifier with the dates the others have, so days on which nothing traded do not count as missing.
- Safe cleaning never touches dates like 03/04/2024 when the data does not settle the order, codes with leading zeros, or
  identical intraday rows without a record id, since two equal trades can both be real.

## Large files

Use **Path and options → File path** instead of uploading. Statistics, histograms and boxes use every row; scatter plots show a sample that
keeps the extremes, and long lines are thinned without losing spikes. Charts say when they do this. Results are cached until the data changes.

Measured on 1 million rows × 15 columns with 2 CPU cores: overview 3 s, quality checks 7 to 13 s, suggested charts 3 s, the first time each is opened.

## Expressions

- Filter: `close > 100 and ticker == "ALFA"`
- New column: `(high - low) / close`
- Names with spaces go in backticks: `` `Trade Size` > 10 ``

## Code

| Path | Content |
|---|---|
| `app.py`, `ui/` | Streamlit interface, one module per section |
| `qde/api.py` | the `import qde` interface |
| `qde/loading.py`, `parsing.py` | reading files; text to numbers, dates and booleans |
| `qde/profiling.py`, `quality.py`, `temporal.py` | structure, checks, time axis |
| `qde/operations.py`, `cleaning.py`, `combine.py` | manipulation, cleaning with log and undo, several datasets |
| `qde/structure.py`, `leaks.py`, `report.py` | hidden copies, groups, unit errors, publication dates; leak check; one-page report |
| `qde/plain.py` | the plain pandas script |
| `qde/plots.py`, `static.py`, `basic.py` | Plotly charts; missingno and seaborn charts; matplotlib versions |
| `notebooks/example.ipynb` | the same workflow from Python |
| `scripts/` | stress test; rebuild the sample data and the notebook |

`qde` does not depend on Streamlit, so you can use it in a notebook.

Tests: `python -m pytest`

## Priorities

Every finding has one, and `d.issues()` is sorted by it.

| Priority | Meaning | Examples |
|---|---|---|
| fix | There is one right thing to do | footers and totals among the rows, dates stored as text, high below low |
| decide | It depends on what the data means | 999 as the largest value, 01/12/2015, possible leaks, missing values |
| just know | Nothing to correct | rare but valid categories, skewed columns |

Nothing is removed or replaced because of a priority. Rows that are not data are left out of the other checks but stay in the table until you drop them.

## What it does not detect

- Codes that only the data dictionary explains, such as an undocumented category 0, 5 or 6.
- Whether a value was really known at the time. *Possible look-ahead* and *Possible leak* are questions, not proof.

- Copies that differ slightly, such as an amount changed by 0.01.
- A price that stays the same for weeks because the feed stopped.
- Dates stored as plain day counts under a name like `x7`. Date-like names, YYYYMMDD and epoch values under date-like names are recognised.
- Unit errors without a date column, in series that jump by themselves (order sizes, volumes), or that last more than two or three rows.
- Whether a big move was real, and splits or dividends that were not adjusted.
- Missing names, such as delisted companies, and values that were revised later.
- Leaks that need two columns together, or that come from how the data was built.
- Codes for missing that look like ordinary values, such as 999 in a column that runs from 0 to 5,000.
- Footers in a column of free text, or footers with most other columns filled in (except a total in the last five rows).
- Whether every stock has the same days, when the day is a number under a name without *date*, *day*, *week*, *month*, *year* or similar. Name both: `d.days(by=..., date=...)`.
- What an anonymous column means. Roles are guessed from names and values, so check the notes.

[RESULTS.md](RESULTS.md) lists what was found and missed on tables with planted errors. The tables were made for this package, so real data will be harder.
Repeat it with `python scripts/stress_test.py`.

## Limits

- Everything is held in memory. Plan for roughly 3 to 5 times the size of the dataset.
- Text checks look at a sample of 5,000 values to decide what a column holds; conversion then reads every value and reports failures.
- Time zones are converted to UTC for analysis.
- Dates stored as text are the slowest part: a file with 460,000 text timestamps takes several seconds to check. Converting them first helps.
- Tables above 400 columns get detailed checks on a sample of the columns; missing values are counted in all of them.
- Undo keeps the last 25 steps.
- The exported scripts cover steps applied to one dataset. Merges and pivots start a new dataset; their code is shown in the preview.
