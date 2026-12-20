import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))


def make_bars(n=1500, seed=1, drift=0.0):
    rng = np.random.default_rng(seed)
    close = 2000.0 + np.cumsum(rng.normal(drift, 1.5, n))
    open_ = np.concatenate([[2000.0], close[:-1]])
    wick = np.abs(rng.normal(0.0, 1.0, (n, 2)))
    high = np.maximum(open_, close) + wick[:, 0]
    low = np.minimum(open_, close) - wick[:, 1]
    time = 1_704_067_200 + 900 * np.arange(n)
    return pd.DataFrame({"time": time, "open": open_, "high": high, "low": low, "close": close})


@pytest.fixture
def bars():
    return make_bars()
