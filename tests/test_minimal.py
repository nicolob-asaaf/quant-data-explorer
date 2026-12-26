"""Item 6: everything essential with only pandas, numpy and matplotlib.

The other libraries are blocked in a fresh Python process, as if they were not installed.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOCK = """
import sys, warnings
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {'plotly', 'seaborn', 'missingno', 'scipy', 'pyarrow', 'openpyxl', 'streamlit'}:
            raise ModuleNotFoundError(f'No module named {name!r}', name=name.split('.')[0])
sys.meta_path.insert(0, Block())
import matplotlib; matplotlib.use('Agg')
"""


def python(code: str) -> str:
    run = subprocess.run([sys.executable, "-c", BLOCK + code], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stderr[-3000:]
    return run.stdout


def test_the_whole_workflow_runs():
    out = python("""
import qde
d = qde.load('sample_data/prices_dirty.csv')
d.overview(); assert len(d.issues()) > 8; d.clean(); d.issues(); d.time(); d.coverage(); d.describe()
d.fill('close', 'forward fill', by='ticker', order='date')
from matplotlib.figure import Figure
for a, k in [(('close',), {}), (('ticker',), {}), (('date',), {}), (('date', 'close'), {'color': 'ticker'}), (('open', 'close'), {'color': 'ticker'}),
             (('close',), {'kind': 'box', 'color': 'ticker'}), (('close',), {'kind': 'density'}), (('open', 'close'), {'kind': 'heatmap'}),
             (('side', 'venue'), {'kind': 'heatmap'}), (('volume',), {'log_x': True})]:
    assert isinstance(d.plot(*a, **k), Figure), a
assert isinstance(d.correlation(), Figure) and len(d.charts(show=False)) >= 4
d.reset()
for v in ('matrix', 'bar', 'heatmap'):
    assert isinstance(d.missing(v), Figure), v
d.report(); d.leaks('close'); d.script(plain=True); d.save('/tmp/qde_min.csv')
assert 'plotly' not in sys.modules
print('DONE')
""")
    assert "DONE" in out and "matplotlib" in out  # it says which library drew the chart


def test_missing_libraries_give_a_clear_message():
    out = python("""
import qde
d = qde.explore(__import__('pandas').DataFrame({'a': [1, 2, None], 'b': [1, None, 3]}), quiet=True)
for name, call in {'openpyxl': lambda: qde.load('sample_data/reference.xlsx'), 'pyarrow': lambda: d.save('/tmp/x.parquet'),
                   'openpyxl ': lambda: d.save('/tmp/x.xlsx'), 'missingno': lambda: d.missing('dendrogram')}.items():
    try: call()
    except (qde.LoadError, qde.OperationError) as e: print(name.strip() in str(e), 'pip install' in str(e))
    else: print('no message for', name)
""")
    assert out.split() == ["True"] * 8


def test_importing_stays_light():
    code = "import sys, qde; print([m for m in ('plotly', 'seaborn', 'missingno', 'scipy', 'openpyxl', 'streamlit') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True).stdout.strip() == "[]"


def test_static_charts_on_request():
    out = python("import sys; sys.meta_path.pop(0)\nimport qde\nd = qde.load('sample_data/prices_dirty.csv', quiet=True)\n"
                 "print(type(d.plot('close')).__module__, type(d.plot('close', static=True)).__module__)")
    assert out.split() == ["plotly.graph_objs._figure", "matplotlib.figure"]
