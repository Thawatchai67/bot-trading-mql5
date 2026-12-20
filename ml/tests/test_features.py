import math

import numpy as np
import pytest

from srea_ml.features import (
    DIRECTIONAL, N_FEATURES, WINDOW, apply_direction_batch, compute_base_batch,
    compute_features, ema, rma, rsi_from_closes, true_range,
)


def window(df, end):
    s = end - WINDOW + 1
    sl = slice(s, end + 1)
    return (df["open"].to_numpy()[sl], df["high"].to_numpy()[sl],
            df["low"].to_numpy()[sl], df["close"].to_numpy()[sl], int(df["time"].iloc[end]))


def test_ema_of_constant_is_constant():
    assert ema([5.0] * 50, 20) == pytest.approx([5.0] * 50)


def test_ema_first_value_is_seed_and_recursion():
    out = ema([1.0, 2.0, 3.0], 3)          # alpha = 0.5
    assert out == pytest.approx([1.0, 1.5, 2.25])


def test_rma_alpha_is_one_over_period():
    assert rma([0.0, 4.0], 4) == pytest.approx([0.0, 1.0])


def test_true_range_uses_previous_close():
    tr = true_range([10, 12, 11], [9, 11, 8], [9.5, 11.5, 10])
    assert tr == pytest.approx([1.0, 2.5, 3.5])


@pytest.mark.parametrize("closes, expected", [
    (list(range(1, 40)), 100.0),          # only gains
    (list(range(40, 1, -1)), 0.0),        # only losses
    ([10.0] * 40, 50.0),                  # flat
])
def test_rsi_edge_cases(closes, expected):
    assert rsi_from_closes(closes, 14) == pytest.approx(expected)


def test_feature_vector_shape_and_bounds(bars):
    f = compute_features(*window(bars, WINDOW + 100), 1)
    assert len(f) == N_FEATURES
    assert all(math.isfinite(v) and -10.0 <= v <= 10.0 for v in f)


def test_direction_flips_only_directional_features(bars):
    w = window(bars, WINDOW + 50)
    buy = np.array(compute_features(*w, 1))
    sell = np.array(compute_features(*w, -1))
    assert np.allclose(sell[DIRECTIONAL], -buy[DIRECTIONAL])
    assert np.allclose(sell[~DIRECTIONAL], buy[~DIRECTIONAL])


def test_window_size_is_enforced(bars):
    o, h, l, c, t = window(bars, WINDOW + 10)
    with pytest.raises(ValueError):
        compute_features(o[1:], h[1:], l[1:], c[1:], t, 1)


def test_invalid_direction_rejected(bars):
    with pytest.raises(ValueError):
        compute_features(*window(bars, WINDOW + 10), 0)


def test_flat_market_has_no_atr_and_is_skipped():
    flat = [100.0] * WINDOW
    assert compute_features(flat, flat, flat, flat, 0, 1) is None


def test_hour_features_use_bar_open_time(bars):
    o, h, l, c, _ = window(bars, WINDOW + 10)
    f = compute_features(o, h, l, c, 6 * 3600, 1)       # 06:00
    assert f[9] == pytest.approx(1.0)
    assert f[10] == pytest.approx(0.0, abs=1e-12)


def test_batch_matches_reference(bars):
    ends = np.array([WINDOW - 1, WINDOW + 3, WINDOW + 250, len(bars) - 1])
    values, atr, valid = compute_base_batch(
        bars["open"], bars["high"], bars["low"], bars["close"], bars["time"], ends, chunk=3)
    assert valid.all()
    for d in (1, -1):
        batch = apply_direction_batch(values, d)
        for row, e in zip(batch, ends):
            ref = compute_features(*window(bars, e), d)
            assert np.allclose(row, ref, rtol=1e-12, atol=1e-12)


def test_features_do_not_look_ahead(bars):
    end = WINDOW + 200
    before = compute_features(*window(bars, end), 1)
    changed = bars.copy()
    changed.loc[end + 1:, ["open", "high", "low", "close"]] *= 1.5
    after = compute_features(*window(changed, end), 1)
    assert before == after
