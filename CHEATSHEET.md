# qde on one page

```python
%pip install "quant-data-explorer[full] @ git+https://github.com/nicolob-asaaf/quant-data-explorer.git@main"
import qde                          # no internet? put the qde folder next to the notebook
d = qde.load("file.csv")            # read the notes it prints: they list every guess
```

| # | Command | Use it to |
|---|---|---|
| 1 | `d.report()` | Start here. What one row is, what is wrong, what is open, **what was not checked** |
| 2 | `d.issues()` | See every finding, why it matters and what to do. The number on the left is used by the next command |
| 3 | `d.rows(3, context=2)` | See the rows behind finding 3, with two neighbours on each side |
| 4 | `d.clean()` | Apply only the fixes with one sensible reading. `d.undo()` takes back the last step |
| 5 | `d.replace("income", {99999999: None})` | Turn a code into a missing value |
| 6 | `d.fix_units("close", rows=[30, 77])` | Correct unit errors you agree with. Without `rows`: all that were listed |
| 7 | `d.time()` and `d.coverage()` | Frequency, gaps, and which identifiers lack dates |
| | `d.days()` | Does every stock have the same days, also with day numbers such as `date_id` |
| 8 | `d.plot("date", "close", color="ticker")` | One argument: distribution. Two: line or scatter. `d.missing()` for gaps |
| | `d.report().to_pdf("report.pdf")` | The full version on paper, with a plot per flagged column and code to copy |
| | `d.fixes()`, `d.fixes("fixes.py")` | Pandas code for every finding. Lines without # have one sensible reading; lines with # are choices |
| | `qde.explore(df, target="y")`, then `d.auc()` | With a 0/1 target: columns that separate it almost alone |
| 9 | `d.leaks("target", time="date")` | List features to check **before** modelling |
| 10 | `d.script("steps.py", plain=True)` | Get the same steps in plain pandas. `d.df` is the clean table |

**Joining:** `qde.check_merge(a, b, on="id")` gives the exact row count of each join before you run it.

**Before you model, answer these yourself**

1. What is one row, and which rows belong together? Split by that group, or by time.
2. When was each column known? Join on the publication date, not on the event date.
3. Which values did I change, and why? `d.log`
4. What did nobody check? Read the last part of `d.report()` out loud.
