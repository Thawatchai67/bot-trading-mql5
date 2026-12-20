import numpy as np
import pandas as pd
import pytest

from srea_ml.data import load_history, validate_history
from srea_ml.dataset import build_dataset, time_split, walk_forward_folds
from srea_ml.features import N_FEATURES, WINDOW


def test_dataset_shapes_and_order(bars):
    ds = build_dataset(bars, horizon=16)
    n_bars = len(bars) - 16 - (WINDOW - 1)
    assert ds.X.shape == (2 * n_bars, N_FEATURES)
    assert ds.X.dtype == np.float32
    assert np.isfinite(ds.X).all()
    assert set(np.unique(ds.y)) <= {0, 1}
    assert np.all(np.diff(ds.bar) >= 0)
    assert set(np.unique(ds.direction)) == {-1, 1}


def test_time_split_has_purge_gap(bars):
    ds = build_dataset(bars, horizon=16)
    train, test = time_split(ds.bar, 0.2, purge=16)
    assert ds.bar[train].max() + 16 < ds.bar[test].min()
    assert not (train & test).any()


def test_walk_forward_folds_never_train_on_future(bars):
    ds = build_dataset(bars, horizon=16)
    folds = list(walk_forward_folds(ds.bar, n_folds=4, purge=16))
    assert len(folds) == 4
    for tr, va in folds:
        assert ds.bar[tr].max() + 16 < ds.bar[va].min()


def test_load_history_roundtrip(tmp_path, bars):
    p = tmp_path / "h.csv"
    bars.assign(tick_volume=1, spread=20).to_csv(p, index=False)
    df = load_history(p)
    assert list(df.columns[:5]) == ["time", "open", "high", "low", "close"]
    assert len(df) == len(bars)


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.iloc[::-1], "sorted"),
    (lambda d: pd.concat([d, d.iloc[[-1]]]), "duplicate"),
    (lambda d: d.assign(close=-d["close"]), "positive"),
    (lambda d: d.assign(high=d["low"] - 1), "inconsistent"),
])
def test_validate_history_rejects_bad_data(bars, mutate, message):
    with pytest.raises(ValueError, match=message):
        validate_history(mutate(bars.copy()))
