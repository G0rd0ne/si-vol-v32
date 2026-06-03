"""OHLCV DataFrame validation and normalization. v.3.2"""
from __future__ import annotations

import pandas as pd

from si_vol.exceptions import DataValidationError

__all__ = ["validate_ohlcv"]


def validate_ohlcv(df: pd.DataFrame, secid: str) -> pd.DataFrame:
    """Validates and normalizes OHLCV DataFrame."""
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise DataValidationError(f"{secid}: missing columns {sorted(missing)}")
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = (
        out.dropna(subset=["date", "open", "high", "low", "close"])
        .query("open > 0 and high > 0 and low > 0 and close > 0 and high >= low")
        .sort_values("date")
        .drop_duplicates("date", keep="last")
        .reset_index(drop=True)
    )
    return out
