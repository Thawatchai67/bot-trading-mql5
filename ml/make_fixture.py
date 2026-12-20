"""Generate the feature parity fixture shared by pytest and the MQL5 parity script.

Writes:
    tests/fixtures/feature_fixture_bars.csv      synthetic OHLC bars (time,open,high,low,close)
    tests/fixtures/feature_fixture_expected.csv  end_index,direction,<11 features>

Copy both files to <MT5 data folder>/MQL5/Files/SREA/ and run
MQL5/Scripts/MLParityTest.mq5 to check that MQL5 computes the same features.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from srea_ml.features import FEATURE_NAMES, WINDOW, compute_features  # noqa: E402

FIXTURE_DIR = Path(__file__).resolve().parent / "tests" / "fixtures"
N_BARS = 420
END_INDICES = [WINDOW - 1, WINDOW + 17, WINDOW + 60, N_BARS - 1]


def synthetic_bars(n=N_BARS, seed=7):
    rng = np.random.default_rng(seed)
    t0 = 1_704_067_200  # 2024-01-01 00:00, 15-minute steps
    close = 2000.0 + np.cumsum(rng.normal(0.0, 1.5, n))
    open_ = np.concatenate([[2000.0], close[:-1]])
    wick = np.abs(rng.normal(0.0, 1.0, (n, 2)))
    high = np.maximum(open_, close) + wick[:, 0]
    low = np.minimum(open_, close) - wick[:, 1]
    times = t0 + 900 * np.arange(n)
    # round to 3 decimals like XAUUSDc so CSV round-trips exactly
    return times, np.round(open_, 3), np.round(high, 3), np.round(low, 3), np.round(close, 3)


def expected_rows(times, o, h, l, c):
    rows = []
    for e in END_INDICES:
        s = e - WINDOW + 1
        for d in (1, -1):
            f = compute_features(o[s:e + 1], h[s:e + 1], l[s:e + 1], c[s:e + 1], times[e], d)
            rows.append((e, d, f))
    return rows


def write_fixture(directory=FIXTURE_DIR):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    times, o, h, l, c = synthetic_bars()
    with open(directory / "feature_fixture_bars.csv", "w", encoding="ascii", newline="\n") as fh:
        fh.write("time,open,high,low,close\n")
        for i in range(len(times)):
            fh.write(f"{times[i]},{o[i]:.3f},{h[i]:.3f},{l[i]:.3f},{c[i]:.3f}\n")
    with open(directory / "feature_fixture_expected.csv", "w", encoding="ascii", newline="\n") as fh:
        fh.write("end_index,direction," + ",".join(FEATURE_NAMES) + "\n")
        for e, d, f in expected_rows(times, o, h, l, c):
            fh.write(f"{e},{d}," + ",".join(f"{v:.17g}" for v in f) + "\n")
    return directory


if __name__ == "__main__":
    print(f"fixture written to {write_fixture()}")
