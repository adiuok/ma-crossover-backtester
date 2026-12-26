"""Command-line entry point for the Moving Average Crossover Backtester."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.data_loader import fetch_stock_data, sanitize_ticker
from src.indicators import add_daily_returns, add_moving_averages
from src.strategy import (
    compute_performance_metrics,
    format_metrics_table,
    generate_crossover_signals,
    run_backtest,
)
from src.visualizer import plot_backtest_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for running a custom backtest."""
    parser = argparse.ArgumentParser(
        description="Vectorized 20/50-Day Moving Average Crossover Backtester"
    )
    parser.add_argument("--ticker", type=str, default="^NSEI", help="Yahoo Finance ticker symbol")
    parser.add_argument("--start", type=str, default="2020-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2026-01-01", help="End date (YYYY-MM-DD)")
    parser.add_argument("--short-window", type=int, default=20, help="Fast MA lookback window")
    parser.add_argument("--long-window", type=int, default=50, help="Slow MA lookback window")
    parser.add_argument(
        "--ma-type",
        type=str,
        choices=["sma", "ema"],
        default="sma",
        help="Moving average type (sma or ema)",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=100_000.0,
        help="Initial portfolio capital",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=10.0,
        help="One-way transaction cost in basis points (default: 10 bps = 0.10%%)",
    )
    parser.add_argument(
        "--allow-short",
        action="store_true",
        help="Take short positions instead of holding cash on Death Crosses",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Bypass local cache and download fresh market data",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the matplotlib tear sheet interactively",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prefix = args.ma_type.upper()
    short_col = f"{prefix}_{args.short_window}"
    long_col = f"{prefix}_{args.long_window}"

    # Step 1: Download & cache market data
    df = fetch_stock_data(
        ticker=args.ticker,
        start_date=args.start,
        end_date=args.end,
        force_refresh=args.refresh,
    )

    # Steps 2 & 3: Calculate daily returns and moving averages
    df = add_daily_returns(df)
    df = add_moving_averages(
        df,
        short_window=args.short_window,
        long_window=args.long_window,
        ma_type=args.ma_type,
    )

    # Steps 4 & 5: Generate bias-free signals and simulate strategy returns
    df = generate_crossover_signals(
        df,
        short_col=short_col,
        long_col=long_col,
        allow_short=args.allow_short,
    )
    df = run_backtest(
        df,
        initial_capital=args.capital,
        transaction_cost_bps=args.cost_bps,
    )

    # Step 6: Evaluate risk metrics against Buy & Hold and render tear sheet
    metrics = compute_performance_metrics(df)
    print(f"\nBacktest Summary: {args.ticker.upper()} ({args.start} to {args.end})")
    print(format_metrics_table(metrics))

    output_file = Path("outputs") / f"{sanitize_ticker(args.ticker)}_backtest.png"
    saved = plot_backtest_results(
        df=df,
        metrics=metrics,
        ticker=args.ticker.upper(),
        short_col=short_col,
        long_col=long_col,
        output_path=output_file,
        show=args.show,
    )
    logger.info("Saved backtest tear sheet to %s", saved)


if __name__ == "__main__":
    main()