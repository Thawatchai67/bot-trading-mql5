"""Triple-barrier labels.

For a signal on bar ``t`` in direction ``d`` (+1 buy, -1 sell):

* entry   = close[t]
* target  = entry + d * k * ATR14
* stop    = entry - d * k * ATR14
* label 1 if the target is touched before the stop within ``horizon`` bars,
  otherwise 0 (stop first, both in the same bar, or time out).

Touching both barriers inside one bar counts as a loss because the bar's
intrabar order is unknown. Spread and commission are not modelled.
"""

from __future__ import annotations

import numpy as np


def triple_barrier(h, l, c, end_idx, atr, direction, k=1.0, horizon=16):
    if direction not in (1, -1):
        raise ValueError("direction must be 1 or -1")
    h = np.asarray(h, dtype=np.float64)
    l = np.asarray(l, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    end_idx = np.asarray(end_idx, dtype=np.int64)
    atr = np.asarray(atr, dtype=np.float64)
    if np.any(end_idx + horizon >= len(c)):
        raise ValueError("not enough future bars for the horizon")

    entry = c[end_idx]
    target = entry + direction * k * atr
    stop = entry - direction * k * atr
    label = np.zeros(len(end_idx), dtype=np.int8)
    done = np.zeros(len(end_idx), dtype=bool)
    for j in range(1, horizon + 1):
        hj = h[end_idx + j]
        lj = l[end_idx + j]
        if direction == 1:
            hit_stop = lj <= stop
            hit_target = hj >= target
        else:
            hit_stop = hj >= stop
            hit_target = lj <= target
        win = hit_target & ~hit_stop & ~done
        label[win] = 1
        done |= hit_stop | hit_target
    return label
