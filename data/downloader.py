# data/downloader.py
# Download and cache OHLCV data from yfinance

import yfinance as yf
import pandas as pd
from pathlib import Path
import sys
import os

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import US_TICKERS, JP_TICKERS, START_DATE, END_DATE

CACHE_DIR = Path(__file__).parent / "cache"


def _cache_path(ticker: str) -> Path:
    safe = ticker.replace(".", "_")
    return CACHE_DIR / f"{safe}.parquet"


def _download_single(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download a single ticker with auto_adjust=True."""
    buf_start = (pd.Timestamp(start) - pd.DateOffset(days=400)).strftime("%Y-%m-%d")
    df = yf.download(ticker, start=buf_start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def load_or_download(
    tickers: list,
    start: str = START_DATE,
    end: str = END_DATE,
    force_refresh: bool = False,
) -> dict:
    """
    Load from Parquet cache if available, otherwise download via yfinance.

    Returns:
        dict: ticker -> DataFrame with columns [Open, High, Low, Close, Volume]
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    result = {}

    for ticker in tickers:
        cache_file = _cache_path(ticker)
        if not force_refresh and cache_file.exists():
            df = pd.read_parquet(cache_file)
            # Check if cache covers the required range
            buf_start = (pd.Timestamp(start) - pd.DateOffset(days=400)).strftime("%Y-%m-%d")
            if df.index.min() <= pd.Timestamp(buf_start) and df.index.max() >= pd.Timestamp(end) - pd.DateOffset(days=30):
                result[ticker] = df
                continue

        print(f"  Downloading {ticker}...")
        try:
            df = _download_single(ticker, start, end)
            if df.empty:
                print(f"  WARNING: No data for {ticker}")
                result[ticker] = pd.DataFrame()
                continue
            df.to_parquet(cache_file)
            result[ticker] = df
        except Exception as e:
            print(f"  ERROR downloading {ticker}: {e}")
            result[ticker] = pd.DataFrame()

    return result
