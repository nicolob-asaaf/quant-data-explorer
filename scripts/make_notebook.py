"""Build and execute notebooks/example.ipynb."""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
MD, CODE = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

CELLS = [
    MD("# Exploring a dataset with `import qde`\n\nInstall once with `pip install .` in the project folder. "
       "This notebook takes the dirty sample prices from a raw file to a clean, merged dataset."),
    CODE("%matplotlib inline\nimport sys\nsys.path.insert(0, '..')  # not needed once qde is installed\n\nimport qde\n\nqde.help()"),
    MD("## 1. What is this?"),
    CODE("d = qde.load('../sample_data/prices_dirty.csv')\nd.overview()"),
    CODE("d.describe().round(2)"),
    CODE("d.report()\nNone"),
    MD("## 2. What is wrong?\n\nThe verdict separates likely errors from values that are only unusual."),
    CODE("d.issues()[['verdict', 'problem', 'columns', 'observations', 'examples']]"),
    CODE("d.rows(5)  # the rows behind finding 5"),
    CODE("d.missing()"),
    CODE("d.missing('heatmap')"),
    MD("## 3. Safe fixes first\n\nOnly steps with one sensible reading. The original is kept."),
    CODE("d.safe_steps()"),
    CODE("d.clean()"),
    MD("## 4. Then your own decisions"),
    CODE("d.replace('volume', {-999: None}).drop('close_copy').remove('volume < 0')"),
    CODE("d.outliers('close', 'flag', by='ticker')\nd[d['close_outlier']]"),
    MD("Three closes are about 100 times the open, which points to a decimal slip. The others are plausible and stay."),
    CODE("d.drop('close_outlier').fix_units('close')\nd.log"),
    MD("## 5. Time structure"),
    CODE("d.time()\nd.gaps(explained=True)"),
    CODE("d.coverage()"),
    MD("## 6. Charts"),
    CODE("d.plot('date', 'close', color='ticker', indexed=True)"),
    CODE("d.plot('volume', kind='box', color='ticker', log_y=True)"),
    MD("## 7. Group, pivot, merge"),
    CODE("d.group('ticker', ['close', 'volume'], ['mean', 'min', 'max']).round(2)"),
    CODE("d.pivot('date', 'ticker', 'close').head()"),
    CODE("ref = qde.load('../sample_data/reference.xlsx')\nqde.check_merge(d, ref, left_on='ticker', right_on='symbol').duplicates"),
    MD("GOLF is listed under two sectors, so the join would multiply its rows. Keep one record first."),
    CODE("ref.drop_duplicates('symbol')\nmerged = d.merge(ref, left_on='ticker', right_on='symbol')\nmerged"),
    MD("## 8. Keep the result"),
    CODE("df = d.df  # a normal DataFrame\nprint(d.script(plain=True))"),
]


def main() -> None:
    nb = nbf.v4.new_notebook(cells=CELLS, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbf.write(nb, ROOT / "notebooks" / "example.ipynb")


if __name__ == "__main__":
    main()
