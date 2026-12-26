"""Unit tests verifying indicator math, look-ahead bias prevention, and backtest accounting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.indicators import add_daily_returns, add_moving_averages
from src.strategy import (
    compute_performance_metrics,
    generate_crossover_signals,
    run_backtest,
)


def _sample_price_df(prices: list[float]) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=len(prices), freq="B")
    return pd.DataFrame({"Close": prices}, index=dates)


def test_daily_returns_accuracy() -> None:
    df = _sample_price_df([100.0, 110.0, 99.0])
    out = add_daily_returns(df)

    assert np.isnan(out["Daily_Return"].iloc[0])
    assert out["Daily_Return"].iloc[1] == pytest.approx(0.10)
    assert out["Daily_Return"].iloc[2] == pytest.approx(-0.10)
    assert out["Log_Return"].iloc[1] == pytest.approx(np.log(1.10))


def test_daily_returns_rejects_non_positive_prices() -> None:
    df = _sample_price_df([100.0, 0.0, 105.0])
    with pytest.raises(ValueError, match="non-positive"):
        add_daily_returns(df)


def test_moving_average_warmup_and_validation() -> None:
    df = _sample_price_df(list(range(1, 16)))
    out = add_moving_averages(df, short_window=3, long_window=5)

    assert out["SMA_3"].isna().sum() == 2
    assert out["SMA_5"].isna().sum() == 4
    assert out["SMA_5"].iloc[4] == pytest.approx(3.0)

    with pytest.raises(ValueError, match="strictly less"):
        add_moving_averages(df, short_window=10, long_window=5)


def test_no_lookahead_bias_in_positions() -> None:
    """Signal generated at close of day t must only take effect on day t+1."""
    dates = pd.date_range("2025-01-01", periods=5, freq="B")
    df = pd.DataFrame(
        {
            "Close": [100.0, 100.0, 110.0, 121.0, 121.0],
            "SMA_20": [9.0, 10.0, 12.0, 13.0, 11.0],
            "SMA_50": [10.0, 10.0, 10.0, 10.0, 12.0],
        },
        index=dates,
    )
    df = add_daily_returns(df)
    df = generate_crossover_signals(df, short_col="SMA_20", long_col="SMA_50")

    # Day 2 (index 2): Golden Cross happens at close (+10% jump already occurred)
    assert df["Signal"].iloc[2] == 1
    assert df["Trade"].iloc[2] == 1
    assert df["Position"].iloc[2] == 0  # Must NOT capture day 2's return

    # Day 3 (index 3): Position is now active and captures day 3's +10% return
    assert df["Position"].iloc[3] == 1

    bt = run_backtest(df, initial_capital=100.0, transaction_cost_bps=0.0)
    assert bt["Strategy_Return"].iloc[2] == pytest.approx(0.0)
    assert bt["Strategy_Return"].iloc[3] == pytest.approx(0.10)


def test_transaction_costs_reduce_final_equity() -> None:
    prices = [100.0] * 6 + [102.0, 105.0, 109.0, 114.0, 110.0, 104.0, 98.0, 95.0]
    df = _sample_price_df(prices)
    df = add_daily_returns(df)
    df = add_moving_averages(df, short_window=2, long_window=4)
    df = generate_crossover_signals(df, short_col="SMA_2", long_col="SMA_4")

    bt_zero_cost = run_backtest(df, initial_capital=10_000.0, transaction_cost_bps=0.0)
    bt_with_cost = run_backtest(df, initial_capital=10_000.0, transaction_cost_bps=25.0)

    assert bt_with_cost["Strategy_Equity"].iloc[-1] < bt_zero_cost["Strategy_Equity"].iloc[-1]

    metrics = compute_performance_metrics(bt_with_cost)
    assert "Strategy" in metrics and "Buy & Hold" in metrics