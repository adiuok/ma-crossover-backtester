"""Market data ingestion, validation, and local caching module."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path("data/raw")
REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


def sanitize_ticker(ticker: str) -> str:
    """Convert a ticker symbol into a filesystem-safe identifier."""
    return ticker.strip().upper().replace("^", "IDX_").replace(".", "_")


def _normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance MultiIndex columns and enforce a clean OHLCV schema."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Market data is missing required columns: {missing}")

    cleaned = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    cleaned.index = pd.to_datetime(cleaned.index).tz_localize(None)
    cleaned.index.name = "Date"
    return cleaned.sort_index().dropna(subset=["Close"])


def fetch_stock_data(
    ticker: str,
    start_date: str,
    end_date: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download split- and dividend-adjusted OHLCV stock data with disk caching.

    Args:
        ticker: Yahoo Finance ticker symbol (e.g., '^NSEI', 'RELIANCE.NS', 'AAPL').
        start_date: Inclusive start date in 'YYYY-MM-DD' format.
        end_date: Exclusive end date in 'YYYY-MM-DD' format.
        cache_dir: Local folder used to store cached CSV files.
        force_refresh: If True, bypasses local cache and fetches fresh data.

    Returns:
        Chronologically sorted, timezone-naive OHLCV DataFrame indexed by Date.

    Raises:
        ValueError: If the ticker is invalid or no trading data is returned.
    """
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("Ticker symbol cannot be empty.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_symbol = sanitize_ticker(symbol)
    cache_file = cache_dir / f"{safe_symbol}_{start_date}_{end_date}.csv"

    if cache_file.exists() and not force_refresh:
        logger.info("Loaded cached data for %s from %s", symbol, cache_file)
        return pd.read_csv(cache_file, index_col="Date", parse_dates=True)

    logger.info("Downloading %s (%s to %s)...", symbol, start_date, end_date)
    raw_df = yf.download(
        tickers=symbol,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )

    if raw_df.empty:
        raise ValueError(
            f"No data returned for ticker '{symbol}' between {start_date} and {end_date}."
        )

    cleaned_df = _normalize_schema(raw_df)
    cleaned_df.to_csv(cache_file)
    logger.info("Saved %d trading days to %s", len(cleaned_df), cache_file)
    return cleaned_df
