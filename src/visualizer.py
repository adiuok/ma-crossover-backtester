"""Publication-quality performance visualization for backtest results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import pandas as pd

from src.strategy import PerformanceSummary


def plot_backtest_results(
    df: pd.DataFrame,
    metrics: dict[str, PerformanceSummary],
    ticker: str,
    short_col: str = "SMA_20",
    long_col: str = "SMA_50",
    output_path: Path | None = None,
    show: bool = False,
) -> Path | None:
    """Render a 3-panel tear sheet: signals, equity curves, and drawdowns.

    Args:
        df: Backtested DataFrame containing prices, MAs, trades, equity, and drawdowns.
        metrics: PerformanceSummary mapping returned by compute_performance_metrics.
        ticker: Ticker symbol displayed in the figure title.
        short_col: Fast moving average column name.
        long_col: Slow moving average column name.
        output_path: File path to save the high-DPI PNG chart.
        show: If True, opens an interactive Matplotlib window.

    Returns:
        The saved Path if output_path was provided, otherwise None.
    """
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.edgecolor": "#D0D7DE",
            "axes.linewidth": 0.8,
        }
    )

    fig, (ax_price, ax_equity, ax_dd) = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(14, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 2.0, 1.2], "hspace": 0.14},
    )
    fig.patch.set_facecolor("white")

    strat_m = metrics["Strategy"]
    bench_m = metrics["Buy & Hold"]

    start_str = df.index.min().strftime("%Y-%m-%d")
    end_str = df.index.max().strftime("%Y-%m-%d")
    fig.suptitle(
        f"{ticker} — {short_col}/{long_col} Crossover Strategy vs. Buy & Hold ({start_str} to {end_str})",
        fontsize=14,
        fontweight="bold",
        color="#1F2328",
        y=0.97,
    )

    # Panel 1: Price, Moving Averages, and Crossover Signals
    ax_price.plot(df.index, df["Close"], label="Close Price", color="#1F2937", linewidth=1.2)
    ax_price.plot(df.index, df[short_col], label=short_col, color="#2563EB", linewidth=1.3)
    ax_price.plot(df.index, df[long_col], label=long_col, color="#D97706", linewidth=1.3)

    buys = df[df["Trade"] > 0]
    sells = df[df["Trade"] < 0]
    ax_price.scatter(
        buys.index,
        buys["Close"],
        marker="^",
        color="#16A34A",
        s=65,
        zorder=5,
        label=f"Buy Signal ({len(buys)})",
    )
    ax_price.scatter(
        sells.index,
        sells["Close"],
        marker="v",
        color="#DC2626",
        s=65,
        zorder=5,
        label=f"Sell Signal ({len(sells)})",
    )
    ax_price.set_ylabel("Price", fontsize=10, fontweight="bold")
    ax_price.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax_price.grid(True, linestyle="--", alpha=0.35)
    ax_price.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, ncol=3)

    # Panel 2: Cumulative Equity Curve Comparison
    ax_equity.plot(
        df.index,
        df["Strategy_Equity"],
        label=(
            f"MA Strategy | Return: {strat_m.total_return:.1%} | "
            f"Sharpe: {strat_m.sharpe_ratio:.2f} | Max DD: {strat_m.max_drawdown:.1%}"
        ),
        color="#0F766E",
        linewidth=1.8,
    )
    ax_equity.plot(
        df.index,
        df["Benchmark_Equity"],
        label=(
            f"Buy & Hold  | Return: {bench_m.total_return:.1%} | "
            f"Sharpe: {bench_m.sharpe_ratio:.2f} | Max DD: {bench_m.max_drawdown:.1%}"
        ),
        color="#64748B",
        linewidth=1.5,
        linestyle="--",
    )
    ax_equity.set_ylabel("Portfolio Value", fontsize=10, fontweight="bold")
    ax_equity.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax_equity.grid(True, linestyle="--", alpha=0.35)
    ax_equity.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

    # Panel 3: Underwater Drawdown Curve
    ax_dd.fill_between(
        df.index,
        df["Strategy_Drawdown"],
        0.0,
        color="#0F766E",
        alpha=0.30,
        label="Strategy Drawdown",
    )
    ax_dd.plot(
        df.index,
        df["Benchmark_Drawdown"],
        color="#DC2626",
        linewidth=1.1,
        alpha=0.85,
        label="Buy & Hold Drawdown",
    )
    ax_dd.set_ylabel("Drawdown", fontsize=10, fontweight="bold")
    ax_dd.set_xlabel("Date", fontsize=10, fontweight="bold")
    ax_dd.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax_dd.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_dd.grid(True, linestyle="--", alpha=0.35)
    ax_dd.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9)

    for ax in (ax_price, ax_equity, ax_dd):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    saved_path: Path | None = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        saved_path = output_path

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path