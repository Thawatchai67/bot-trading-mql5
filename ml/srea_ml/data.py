"""Load and validate price history exported by MQL5/Scripts/ExportHistory.mq5."""

from __future__ import annotations

import pandas as pd

REQUIRED = ["time", "open", "high", "low", "close"]


def load_history(path):
    df = pd.read_csv(path)
    df.columns = [col.strip().lower() for col in df.columns]
    missing = [col for col in REQUIRED if col not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = df[REQUIRED + [col for col in df.columns if col not in REQUIRED]]
    df["time"] = df["time"].astype("int64")
    validate_history(df)
    return df.reset_index(drop=True)


def validate_history(df):
    if df.empty:
        raise ValueError("history is empty")
    if not df["time"].is_monotonic_increasing:
        raise ValueError("time must be sorted ascending")
    if df["time"].duplicated().any():
        raise ValueError("duplicate bar times")
    prices = df[["open", "high", "low", "close"]]
    if prices.isna().any().any():
        raise ValueError("prices contain NaN")
    if (prices <= 0).any().any():
        raise ValueError("prices must be positive")
    bad = (df["high"] < df[["open", "close", "low"]].max(axis=1)) | \
          (df["low"] > df[["open", "close", "high"]].min(axis=1))
    if bad.any():
        raise ValueError(f"{int(bad.sum())} bars have high/low inconsistent with open/close")
