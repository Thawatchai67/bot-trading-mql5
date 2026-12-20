"""Build a supervised dataset: one row per (bar, direction)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import WINDOW, apply_direction_batch, compute_base_batch
from .labeling import triple_barrier


@dataclass
class Dataset:
    X: np.ndarray        # float32 [rows, N_FEATURES]
    y: np.ndarray        # int8 [rows]
    bar: np.ndarray      # index of the signal bar for each row
    time: np.ndarray     # open time of the signal bar
    direction: np.ndarray


def build_dataset(df, horizon=16, k=1.0):
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    t = df["time"].to_numpy()
    end_idx = np.arange(WINDOW - 1, len(df) - horizon)
    if len(end_idx) == 0:
        raise ValueError(f"need more than {WINDOW + horizon} bars")

    values, atr, valid = compute_base_batch(o, h, l, c, t, end_idx)
    end_idx, values, atr = end_idx[valid], values[valid], atr[valid]

    parts = []
    for d in (1, -1):
        X = apply_direction_batch(values, d).astype(np.float32)
        y = triple_barrier(h, l, c, end_idx, atr, d, k=k, horizon=horizon)
        parts.append((X, y, end_idx, np.full(len(end_idx), d, dtype=np.int8)))

    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    bar = np.concatenate([p[2] for p in parts])
    direction = np.concatenate([p[3] for p in parts])
    order = np.lexsort((-direction, bar))   # time order, buy row before sell row
    X, y, bar, direction = X[order], y[order], bar[order], direction[order]
    return Dataset(X=X, y=y, bar=bar, time=t[bar], direction=direction)


def time_split(bar, holdout_fraction=0.2, purge=16):
    """Train rows strictly before the holdout start minus ``purge`` bars.

    Labels look ``horizon`` bars ahead, so a purge of at least the horizon
    keeps training labels from overlapping the holdout period.
    """
    bars = np.unique(bar)
    cut = bars[int(len(bars) * (1.0 - holdout_fraction))]
    train = bar < cut - purge
    test = bar >= cut
    return train, test


def walk_forward_folds(bar, n_folds=5, purge=16):
    """Expanding-window folds over the rows given (already time ordered)."""
    bars = np.unique(bar)
    edges = np.linspace(0, len(bars), n_folds + 2).astype(int)
    for i in range(1, n_folds + 1):
        val_start = bars[edges[i]]
        val_end = bars[min(edges[i + 1], len(bars) - 1)]
        train = bar < val_start - purge
        val = (bar >= val_start) & (bar < val_end)
        if train.any() and val.any():
            yield train, val
