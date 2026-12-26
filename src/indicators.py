"""Financial return calculations and technical indicator transformations."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


def add_daily_returns(
    df: pd.DataFrame,
    price_col: str = "Close",
) -> pd.DataFrame:
    """Compute vectorized simple and logarithmic daily returns.

    Args:
        df: Chronologically sorted market data containing a price column.
        price_col: Column name used to calculate returns (defaults to 'Close').

    Returns:
        A new DataFrame with 'Daily_Return' and 'Log_Return' columns appended.

    Raises:
        ValueError: If price_col is missing or contains non-positive values.
    """
    if price_col not in df.columns:
        raise ValueError(f"Required column '{price_col}' not found in DataFrame.")

    if (df[price_col] <= 0).any():
        raise ValueError(
            f"Column '{price_col}' contains non-positive values; cannot compute log returns."
        )

    result = df.copy()
    result["Daily_Return"] = result[price_col].pct_change()
    result["Log_Return"] = np.log(result[price_col] / result[price_col].shift(1))
    return result


def add_moving_averages(
    df: pd.DataFrame,
    short_window: int = 20,
    long_window: int = 50,
    price_col: str = "Close",
    ma_type: Literal["sma", "ema"] = "sma",
) -> pd.DataFrame:
    """Add short- and long-window moving averages and their normalized spread.

    Args:
        df: Chronologically sorted market data containing a price column.
        short_window: Lookback period in trading days for the fast MA (default: 20).
        long_window: Lookback period in trading days for the slow MA (default: 50).
        price_col: Column name used to compute the averages (default: 'Close').
        ma_type: Moving average method, either 'sma' (Simple) or 'ema' (Exponential).

    Returns:
        A new DataFrame with short MA, long MA, and relative MA spread columns.

    Raises:
        ValueError: If inputs are invalid or dataset is shorter than long_window.
    """
    if price_col not in df.columns:
        raise ValueError(f"Required column '{price_col}' not found in DataFrame.")
    if short_window <= 0 or long_window <= 0:
        raise ValueError("Moving average windows must be positive integers.")
    if short_window >= long_window:
        raise ValueError(
            f"short_window ({short_window}) must be strictly less than long_window ({long_window})."
        )
    if len(df) < long_window:
        raise ValueError(
            f"Dataset has {len(df)} rows, which is fewer than long_window ({long_window})."
        )

    method = ma_type.lower()
    if method not in {"sma", "ema"}:
        raise ValueError("ma_type must be either 'sma' or 'ema'.")

    result = df.copy()
    prefix = method.upper()
    short_col = f"{prefix}_{short_window}"
    long_col = f"{prefix}_{long_window}"

    if method == "sma":
        result[short_col] = (
            result[price_col].rolling(window=short_window, min_periods=short_window).mean()
        )
        result[long_col] = (
            result[price_col].rolling(window=long_window, min_periods=long_window).mean()
        )
    else:
        result[short_col] = (
            result[price_col].ewm(span=short_window, adjust=False, min_periods=short_window).mean()
        )
        result[long_col] = (
            result[price_col].ewm(span=long_window, adjust=False, min_periods=long_window).mean()
        )

    result["MA_Spread"] = (result[short_col] - result[long_col]) / result[long_col]
    return result
