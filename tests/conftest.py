import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def dirty() -> pd.DataFrame:
    from qde.loading import load_file

    return load_file(ROOT / "sample_data" / "prices_dirty.csv")[0].df


@pytest.fixture()
def reference() -> pd.DataFrame:
    from qde.loading import load_file

    return load_file(ROOT / "sample_data" / "reference.xlsx")[0].df
