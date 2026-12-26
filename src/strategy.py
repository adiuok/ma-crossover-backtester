"""Signal generation, bias-free backtest execution, and risk/return analytics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PerformanceSummary:
    """Institutional risk-adjusted performance metrics for a return stream."""

    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    time_in_market: float
    completed_trades: int
    win_rate: float


def generate_crossover_signals(
    df: pd.DataFrame,
    short_col: str = "SMA_20",
    long_col: str = "SMA_50",
    allow_short: bool = False,
) -> pd.DataFrame:
    """Generate vectorized moving-average crossover signals without look-ahead bias.

    A Golden Cross (short MA > long MA) generates a long signal (+1).
    A Death Cross (short MA <= long MA) exits to cash (0), or enters short (-1)
    if ``allow_short=True``. Executed ``Position`` is lagged by one trading day
    so decisions made at close t only capture returns starting on day t+1.

    Args:
        df: Market DataFrame containing both moving average columns.
        short_col: Column name for the fast moving average (default: 'SMA_20').
        long_col: Column name for the slow moving average (default: 'SMA_50').
        allow_short: If True, take short positions (-1) when fast MA <= slow MA.

    Returns:
        A new DataFrame with 'Signal', 'Trade', and 'Position' columns appended.
    """
    missing = [col for col in (short_col, long_col) if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required indicator columns: {missing}")

    result = df.copy()
    valid_mask = result[short_col].notna() & result[long_col].notna()
    bearish_state = -1 if allow_short else 0

    result["Signal"] = np.where(
        valid_mask,
        np.where(result[short_col] > result[long_col], 1, bearish_state),
        0,
    ).astype(int)

    result["Trade"] = result["Signal"].diff().fillna(0).astype(int)
    result["Position"] = result["Signal"].shift(1).fillna(0).astype(int)
    return result


def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = 100_000.0,
    transaction_cost_bps: float = 10.0,
) -> pd.DataFrame:
    """Simulate strategy and buy-and-hold equity curves net of transaction costs.

    Args:
        df: DataFrame containing 'Daily_Return' and lagged 'Position' columns.
        initial_capital: Starting portfolio value (default: 100,000).
        transaction_cost_bps: One-way execution cost + slippage in basis points
            (10 bps = 0.10% per position change).

    Returns:
        A new DataFrame with strategy returns, equity curves, and drawdowns.
    """
    missing = [col for col in ("Daily_Return", "Position") if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for backtest: {missing}")
    if initial_capital <= 0:
        raise ValueError("initial_capital must be strictly positive.")
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps cannot be negative.")

    result = df.copy()
    market_ret = result["Daily_Return"].fillna(0.0)
    turnover = result["Position"].diff().abs().fillna(0.0)
    tx_cost = turnover * (transaction_cost_bps / 10_000.0)

    result["Strategy_Return"] = (result["Position"] * market_ret) - tx_cost
    result["Benchmark_Equity"] = initial_capital * (1.0 + market_ret).cumprod()
    result["Strategy_Equity"] = initial_capital * (1.0 + result["Strategy_Return"]).cumprod()

    result["Benchmark_Drawdown"] = (
        result["Benchmark_Equity"] / result["Benchmark_Equity"].cummax() - 1.0
    )
    result["Strategy_Drawdown"] = (
        result["Strategy_Equity"] / result["Strategy_Equity"].cummax() - 1.0
    )
    return result


def _compute_round_trip_stats(df: pd.DataFrame) -> tuple[int, float]:
    """Compute completed trade count and round-trip win rate."""
    positions = df["Position"].to_numpy()
    returns = df["Strategy_Return"].fillna(0.0).to_numpy()

    closed_returns: list[float] = []
    prev_pos = 0
    trade_growth = 1.0

    for pos, ret in zip(positions, returns):
        if prev_pos == 0 and pos != 0:
            trade_growth = 1.0 + ret
        elif prev_pos != 0 and pos == prev_pos:
            trade_growth *= 1.0 + ret
        elif prev_pos != 0 and pos == 0:
            trade_growth *= 1.0 + ret
            closed_returns.append(trade_growth - 1.0)
            trade_growth = 1.0
        elif prev_pos != 0 and pos != prev_pos:
            closed_returns.append(trade_growth - 1.0)
            trade_growth = 1.0 + ret
        prev_pos = pos

    if not closed_returns:
        return 0, 0.0

    wins = sum(1 for r in closed_returns if r > 0.0)
    return len(closed_returns), wins / len(closed_returns)


def _summarize_series(
    returns: pd.Series,
    equity: pd.Series,
    drawdown: pd.Series,
    time_in_market: float,
    completed_trades: int,
    win_rate: float,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> PerformanceSummary:
    """Compute standardized risk and return metrics for a single equity stream."""
    clean_ret = returns.dropna()
    n_periods = len(clean_ret)

    total_return = (equity.iloc[-1] / equity.iloc[0]) - 1.0 if len(equity) > 1 else 0.0
    years = n_periods / periods_per_year
    cagr = (1.0 + total_return) ** (1.0 / years) - 1.0 if years > 0 and total_return > -1.0 else 0.0

    ann_vol = float(clean_ret.std(ddof=1) * np.sqrt(periods_per_year)) if n_periods > 1 else 0.0
    rf_daily = risk_free_rate / periods_per_year
    excess = clean_ret - rf_daily

    sharpe = (
        float((excess.mean() / excess.std(ddof=1)) * np.sqrt(periods_per_year))
        if n_periods > 1 and excess.std(ddof=1) > 0
        else 0.0
    )

    downside_diff = np.minimum(excess.to_numpy(), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside_diff**2))) if n_periods > 0 else 0.0
    sortino = (
        float((excess.mean() / downside_dev) * np.sqrt(periods_per_year))
        if downside_dev > 0
        else 0.0
    )

    max_dd = float(drawdown.min()) if len(drawdown) > 0 else 0.0
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    return PerformanceSummary(
        total_return=float(total_return),
        cagr=float(cagr),
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        calmar_ratio=calmar,
        time_in_market=time_in_market,
        completed_trades=completed_trades,
        win_rate=win_rate,
    )


def compute_performance_metrics(
    df: pd.DataFrame,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> dict[str, PerformanceSummary]:
    """Compare strategy performance against a passive buy-and-hold benchmark."""
    completed_trades, win_rate = _compute_round_trip_stats(df)
    time_in_market = float((df["Position"] != 0).mean())

    strategy_summary = _summarize_series(
        returns=df["Strategy_Return"],
        equity=df["Strategy_Equity"],
        drawdown=df["Strategy_Drawdown"],
        time_in_market=time_in_market,
        completed_trades=completed_trades,
        win_rate=win_rate,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )

    benchmark_summary = _summarize_series(
        returns=df["Daily_Return"],
        equity=df["Benchmark_Equity"],
        drawdown=df["Benchmark_Drawdown"],
        time_in_market=1.0,
        completed_trades=1,
        win_rate=1.0 if df["Benchmark_Equity"].iloc[-1] > df["Benchmark_Equity"].iloc[0] else 0.0,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )

    return {"Strategy": strategy_summary, "Buy & Hold": benchmark_summary}


def format_metrics_table(metrics: dict[str, PerformanceSummary]) -> str:
    """Format strategy vs. benchmark metrics into a clean CLI report table."""
    strat = metrics["Strategy"]
    bench = metrics["Buy & Hold"]

    rows = [
        ("Total Return", f"{strat.total_return:>10.2%}", f"{bench.total_return:>10.2%}"),
        ("CAGR", f"{strat.cagr:>10.2%}", f"{bench.cagr:>10.2%}"),
        (
            "Annualized Volatility",
            f"{strat.annualized_volatility:>10.2%}",
            f"{bench.annualized_volatility:>10.2%}",
        ),
        ("Sharpe Ratio", f"{strat.sharpe_ratio:>10.2f}", f"{bench.sharpe_ratio:>10.2f}"),
        ("Sortino Ratio", f"{strat.sortino_ratio:>10.2f}", f"{bench.sortino_ratio:>10.2f}"),
        ("Max Drawdown", f"{strat.max_drawdown:>10.2%}", f"{bench.max_drawdown:>10.2%}"),
        ("Calmar Ratio", f"{strat.calmar_ratio:>10.2f}", f"{bench.calmar_ratio:>10.2f}"),
        ("Time in Market", f"{strat.time_in_market:>10.1%}", f"{bench.time_in_market:>10.1%}"),
        ("Completed Trades", f"{strat.completed_trades:>10d}", f"{bench.completed_trades:>10d}"),
        ("Round-Trip Win Rate", f"{strat.win_rate:>10.1%}", f"{'N/A':>10s}"),
    ]

    divider = "-" * 54
    lines = [
        divider,
        f"{'Metric':<26} | {'Strategy':>10} | {'Buy & Hold':>10}",
        divider,
        *(f"{name:<26} | {s_val} | {b_val}" for name, s_val, b_val in rows),
        divider,
    ]
    return "\n".join(lines)