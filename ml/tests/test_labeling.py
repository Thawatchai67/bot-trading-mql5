import numpy as np
import pytest

from srea_ml.labeling import triple_barrier

# entry close = 100, ATR = 1 -> buy target 101 / stop 99


def label(highs, lows, direction, horizon=3):
    h = np.array([100.0] + highs)
    l = np.array([100.0] + lows)
    c = np.full(len(h), 100.0)
    return int(triple_barrier(h, l, c, [0], [1.0], direction, k=1.0, horizon=horizon)[0])


def test_buy_target_first_is_win():
    assert label([100.5, 101.2, 100.0], [99.8, 99.9, 98.0], 1) == 1


def test_buy_stop_first_is_loss():
    assert label([100.5, 101.5, 100.0], [98.9, 99.5, 99.5], 1) == 0


def test_both_barriers_in_same_bar_counts_as_loss():
    assert label([101.5, 100.0, 100.0], [98.5, 100.0, 100.0], 1) == 0


def test_timeout_is_loss():
    assert label([100.5, 100.6, 100.7], [99.5, 99.4, 99.3], 1) == 0


def test_bar_beyond_horizon_is_ignored():
    assert label([100.5, 100.6, 105.0], [99.5, 99.4, 99.3], 1, horizon=2) == 0


def test_sell_is_mirrored():
    assert label([100.2, 100.1, 100.0], [99.5, 98.9, 98.0], -1) == 1
    assert label([101.1, 100.1, 100.0], [99.5, 98.9, 98.0], -1) == 0


def test_needs_enough_future_bars():
    with pytest.raises(ValueError):
        triple_barrier([1, 1], [1, 1], [1, 1], [0], [1.0], 1, horizon=5)
