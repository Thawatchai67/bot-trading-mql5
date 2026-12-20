"""Feature calculation for the ML signal filter.

The same calculation is implemented in MQL5 (MQL5/Include/SREA/MLFeatures.mqh).
Both sides must stay identical, so:

* every feature is computed from a fixed window of WINDOW closed bars
  (oldest first), never from indicator buffers with a different warm-up;
* the order of floating point operations mirrors the MQL5 code;
* ``compute_features`` is the readable reference and ``compute_base_batch``
  is the vectorised version used for training. Tests check they agree.

All features are scale free (divided by ATR or bounded), so the model can be
used across brokers whose price digits differ.
"""

from __future__ import annotations

import math

import numpy as np

WINDOW = 300
N_FEATURES = 11
CLIP = 10.0

FEATURE_NAMES = [
    "ema20_ema50_atr",     # d * (EMA20 - EMA50) / ATR14
    "close_ema200_atr",    # d * (close - EMA200) / ATR14
    "rsi14_centered",      # d * (RSI14 - 50) / 50
    "macd_hist_atr",       # d * MACD histogram (12,26,9) / ATR14
    "atr14_atr100",        # ATR14 / ATR100 (volatility regime, not directional)
    "ret1_atr",            # d * (close - close[1 bar ago]) / ATR14
    "ret4_atr",            # d * (close - close[4 bars ago]) / ATR14
    "ret16_atr",           # d * (close - close[16 bars ago]) / ATR14
    "range20_pos",         # d * (position of close in 20-bar high/low range - 0.5)
    "hour_sin",            # sin(2*pi*hour/24) of the newest bar open time
    "hour_cos",            # cos(2*pi*hour/24)
]

# Features multiplied by the trade direction (+1 buy / -1 sell).
DIRECTIONAL = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0], dtype=bool)


# ---------------------------------------------------------------------------
# Reference (scalar) implementation
# ---------------------------------------------------------------------------
def ema(x, period):
    a = 2.0 / (period + 1.0)
    out = [0.0] * len(x)
    out[0] = float(x[0])
    for i in range(1, len(x)):
        out[i] = a * float(x[i]) + (1.0 - a) * out[i - 1]
    return out


def rma(x, period):
    a = 1.0 / period
    out = [0.0] * len(x)
    out[0] = float(x[0])
    for i in range(1, len(x)):
        out[i] = a * float(x[i]) + (1.0 - a) * out[i - 1]
    return out


def true_range(h, l, c):
    tr = [0.0] * len(h)
    tr[0] = float(h[0]) - float(l[0])
    for i in range(1, len(h)):
        a = float(h[i]) - float(l[i])
        b = abs(float(h[i]) - float(c[i - 1]))
        d = abs(float(l[i]) - float(c[i - 1]))
        tr[i] = max(a, max(b, d))
    return tr


def rsi_from_closes(c, period=14):
    gain = []
    loss = []
    for i in range(1, len(c)):
        diff = float(c[i]) - float(c[i - 1])
        gain.append(diff if diff > 0.0 else 0.0)
        loss.append(-diff if diff < 0.0 else 0.0)
    ag = rma(gain, period)[-1]
    al = rma(loss, period)[-1]
    if al == 0.0:
        return 50.0 if ag == 0.0 else 100.0
    return 100.0 - 100.0 / (1.0 + ag / al)


def _clip(v):
    if v > CLIP:
        return CLIP
    if v < -CLIP:
        return -CLIP
    return v


def base_values(o, h, l, c, last_time):
    """Direction-free values for one window. Returns None if ATR is not positive."""
    n = len(c)
    if n != WINDOW:
        raise ValueError(f"window must have {WINDOW} bars, got {n}")
    close = float(c[-1])
    tr = true_range(h, l, c)
    atr14 = rma(tr, 14)[-1]
    atr100 = rma(tr, 100)[-1]
    if not (atr14 > 0.0 and atr100 > 0.0):
        return None
    e20 = ema(c, 20)[-1]
    e50 = ema(c, 50)[-1]
    e200 = ema(c, 200)[-1]
    rsi = rsi_from_closes(c, 14)
    e12 = ema(c, 12)
    e26 = ema(c, 26)
    macd = [e12[i] - e26[i] for i in range(n)]
    sig = ema(macd, 9)
    hist = macd[-1] - sig[-1]
    hh = max(float(v) for v in h[-20:])
    ll = min(float(v) for v in l[-20:])
    pos = (close - ll) / (hh - ll) if hh > ll else 0.5
    hour = (int(last_time) // 3600) % 24
    ang = 2.0 * math.pi * hour / 24.0
    return {
        "atr14": atr14,
        "values": [
            (e20 - e50) / atr14,
            (close - e200) / atr14,
            (rsi - 50.0) / 50.0,
            hist / atr14,
            atr14 / atr100,
            (close - float(c[-2])) / atr14,
            (close - float(c[-5])) / atr14,
            (close - float(c[-17])) / atr14,
            pos - 0.5,
            math.sin(ang),
            math.cos(ang),
        ],
    }


def apply_direction(values, direction):
    if direction not in (1, -1):
        raise ValueError("direction must be 1 or -1")
    out = []
    for i, v in enumerate(values):
        out.append(_clip(direction * v if DIRECTIONAL[i] else v))
    return out


def compute_features(o, h, l, c, last_time, direction):
    """Reference feature vector (list of N_FEATURES floats) or None."""
    base = base_values(o, h, l, c, last_time)
    if base is None:
        return None
    return apply_direction(base["values"], direction)


# ---------------------------------------------------------------------------
# Vectorised implementation for training
# ---------------------------------------------------------------------------
def _ema_batch(x, period):
    a = 2.0 / (period + 1.0)
    out = np.empty_like(x)
    out[:, 0] = x[:, 0]
    for i in range(1, x.shape[1]):
        out[:, i] = a * x[:, i] + (1.0 - a) * out[:, i - 1]
    return out


def _rma_last_batch(x, period):
    a = 1.0 / period
    acc = x[:, 0].copy()
    for i in range(1, x.shape[1]):
        acc = a * x[:, i] + (1.0 - a) * acc
    return acc


def compute_base_batch(o, h, l, c, times, end_idx, chunk=4000):
    """Base values for many windows.

    ``end_idx`` holds the index of the newest bar of each window.
    Returns (values[B, N_FEATURES], atr14[B], valid[B]).
    """
    o = np.asarray(o, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    l = np.asarray(l, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    times = np.asarray(times, dtype=np.int64)
    end_idx = np.asarray(end_idx, dtype=np.int64)
    if np.any(end_idx < WINDOW - 1) or np.any(end_idx >= len(c)):
        raise ValueError("end_idx out of range for the window size")

    values = np.empty((len(end_idx), N_FEATURES), dtype=np.float64)
    atr = np.empty(len(end_idx), dtype=np.float64)
    offs = np.arange(-WINDOW + 1, 1)
    for s in range(0, len(end_idx), chunk):
        e = end_idx[s:s + chunk]
        win = e[:, None] + offs[None, :]
        H, L, C = h[win], l[win], c[win]

        tr = np.empty_like(C)
        tr[:, 0] = H[:, 0] - L[:, 0]
        a = H[:, 1:] - L[:, 1:]
        b = np.abs(H[:, 1:] - C[:, :-1])
        d = np.abs(L[:, 1:] - C[:, :-1])
        tr[:, 1:] = np.maximum(a, np.maximum(b, d))
        atr14 = _rma_last_batch(tr, 14)
        atr100 = _rma_last_batch(tr, 100)

        e20 = _ema_batch(C, 20)[:, -1]
        e50 = _ema_batch(C, 50)[:, -1]
        e200 = _ema_batch(C, 200)[:, -1]

        diff = C[:, 1:] - C[:, :-1]
        gain = np.where(diff > 0.0, diff, 0.0)
        loss = np.where(diff < 0.0, -diff, 0.0)
        ag = _rma_last_batch(gain, 14)
        al = _rma_last_batch(loss, 14)
        with np.errstate(divide="ignore", invalid="ignore"):
            rsi = np.where(al == 0.0, np.where(ag == 0.0, 50.0, 100.0),
                           100.0 - 100.0 / (1.0 + ag / al))

        macd = _ema_batch(C, 12) - _ema_batch(C, 26)
        sig = _ema_batch(macd, 9)
        hist = macd[:, -1] - sig[:, -1]

        hh = H[:, -20:].max(axis=1)
        ll = L[:, -20:].min(axis=1)
        close = C[:, -1]
        with np.errstate(divide="ignore", invalid="ignore"):
            pos = np.where(hh > ll, (close - ll) / (hh - ll), 0.5)

        hour = (times[e] // 3600) % 24
        ang = 2.0 * math.pi * hour / 24.0

        ok = (atr14 > 0.0) & (atr100 > 0.0)
        safe = np.where(ok, atr14, 1.0)
        safe100 = np.where(ok, atr100, 1.0)
        v = np.column_stack([
            (e20 - e50) / safe,
            (close - e200) / safe,
            (rsi - 50.0) / 50.0,
            hist / safe,
            safe / safe100,
            (close - C[:, -2]) / safe,
            (close - C[:, -5]) / safe,
            (close - C[:, -17]) / safe,
            pos - 0.5,
            np.sin(ang),
            np.cos(ang),
        ])
        values[s:s + chunk] = v
        atr[s:s + chunk] = atr14
        if s == 0:
            valid = ok
        else:
            valid = np.concatenate([valid, ok])
    return values, atr, valid


def apply_direction_batch(values, direction):
    if direction not in (1, -1):
        raise ValueError("direction must be 1 or -1")
    out = values.copy()
    out[:, DIRECTIONAL] *= direction
    return np.clip(out, -CLIP, CLIP)
