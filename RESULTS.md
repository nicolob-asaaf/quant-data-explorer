# Results on tables with planted errors

17 small tables with known errors, scored in the same way for versions 1.2.0 and 2.0.0.

| | 1.2.0 | 2.0.0 |
|---|---|---|
| Planted errors found | 28 of 43 | 40 of 43 |
| False alarms | 8 | 0 |
| The same tables with 20 other random seeds (without the 1 million rows) | 540 of 820 | 760 of 820 |
| False alarms in those 320 tables | 144 | 4 |

An error counts as found only when the right kind of finding names the right column and covers every planted row. A false alarm is any other finding
marked "likely error" or "needs review".

| Dataset | Planted | Found before | Found now | Still missed | False alarms before | Now | Seconds before | Now |
|---|---|---|---|---|---|---|---|---|
| Daily prices | 4 | 2 | 4 | – | Invalid data type: date (2000) | – | 0.4 | 0.5 |
| Order book | 4 | 4 | 4 | – | – | – | 0.1 | 0.1 |
| Credit, yes/no target | 6 | 3 | 6 | – | – | – | 0.2 | 0.3 |
| Energy, hidden dates | 3 | 1 | 2 | day number without a hint | – | – | 0.4 | 0.4 |
| Monthly macro | 3 | 1 | 3 | – | Invalid data type: published_at (298) | – | 0.2 | 0.3 |
| Time zones | 2 | 1 | 2 | – | – | – | 0.2 | 0.2 |
| Mixed date formats | 3 | 3 | 3 | – | – | – | 0.3 | 0.3 |
| All text | 4 | 4 | 4 | – | – | – | 0.4 | 0.4 |
| Empty column | 4 | 4 | 4 | – | – | – | 0.1 | 0.2 |
| A single row | 2 | 1 | 2 | – | Invalid data type: date (1) | – | 0.1 | 0.1 |
| Repeated names | 3 | 3 | 3 | – | – | – | 0.1 | 0.2 |
| Near copies | 1 | 0 | 0 | 15 copies that differ by 0.01 | Invalid data type: when (915) | – | 0.2 | 0.2 |
| Signals and leaks | 2 | 0 | 1 | price stuck for 31 days | Invalid data type: date (1000) | – | 0.2 | 0.3 |
| Clean prices | 0 | 0 | 0 | – | Invalid data type: date (2000) | – | 0.4 | 0.4 |
| Clean features | 0 | 0 | 0 | – | – | – | 0.2 | 0.2 |
| Clean hourly energy | 0 | 0 | 0 | – | Invalid data type: time (4000) | – | 0.2 | 0.3 |
| 1 million rows | 2 | 1 | 2 | – | Invalid data type: timestamp (1000000) | – | 26.2 | 16.6 |

## Read this before trusting the table

- The tables and the package have the same author, so these errors are the kind it was built to look for. Real data will be harder.
- The first run of this test found 37 and gave 3 false alarms. The bugs behind that were fixed, so this table is no longer an independent test of them.
  The 20 other seeds were run afterwards and repeat the same three misses.
- Version 1.2.0 did list the wrong prices, but as "outliers", without the factor or the rows before and after. It also called every date column of a CSV file
  a "likely error": that is most of its false alarms.
- On 16 public files (credit, battery storage, order book, ticks, take-home exercises) the new unit check first gave a false alarm on real order sizes.
  It was fixed and is now a test. No true errors are known for those files, so nothing can be said about misses there.
- Seconds are for reading the file, the overview, all checks and the leak check, on 2 CPU cores.

Repeat it: `python scripts/stress_test.py`
