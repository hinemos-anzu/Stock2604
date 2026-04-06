# data/preprocessor.py
# Return computation and date alignment for US/Japan sector ETFs

import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import US_TICKERS, JP_TICKERS


def compute_us_returns(raw_data: dict) -> pd.DataFrame:
    """
    US ETFs: log close-to-close returns.
    r_US[t] = log(Close[t] / Close[t-1])
    """
    frames = {}
    for ticker in US_TICKERS:
        df = raw_data.get(ticker, pd.DataFrame())
        if df.empty or "Close" not in df.columns:
            continue
        close = df["Close"].dropna()
        ret = np.log(close / close.shift(1)).dropna()
        frames[ticker] = ret

    if not frames:
        return pd.DataFrame()

    result = pd.DataFrame(frames)
    result.index = pd.to_datetime(result.index).tz_localize(None)
    result = result.sort_index()
    # Drop rows where all US tickers are NaN
    result = result.dropna(how="all")
    return result


def compute_jp_returns(raw_data: dict) -> tuple:
    """
    Japan ETFs: log open-to-close returns on the same day.
    r_JP[t] = log(Close[t] / Open[t])

    Fallback: if Open is NaN or zero, use close-to-close.

    Returns:
        (jp_openclose, valid_open_mask)
        jp_openclose: DataFrame (date x ticker), log open-to-close returns
        valid_open_mask: DataFrame (date x ticker), True where Open data was used
    """
    oc_frames = {}
    mask_frames = {}

    for ticker in JP_TICKERS:
        df = raw_data.get(ticker, pd.DataFrame())
        if df.empty or "Close" not in df.columns:
            continue

        close = df["Close"]
        open_ = df.get("Open", pd.Series(dtype=float))

        # Build open-to-close series
        if open_ is not None and not open_.empty:
            has_open = (~open_.isna()) & (open_ > 0)
            # Where open is valid, use log(Close/Open)
            oc = pd.Series(index=close.index, dtype=float)
            valid_idx = close.index[has_open.reindex(close.index, fill_value=False)]
            invalid_idx = close.index[~has_open.reindex(close.index, fill_value=False)]

            if len(valid_idx) > 0:
                oc.loc[valid_idx] = np.log(
                    close.loc[valid_idx] / open_.reindex(valid_idx)
                )
            # Fallback: close-to-close for days without open
            if len(invalid_idx) > 0:
                cc = np.log(close / close.shift(1))
                oc.loc[invalid_idx] = cc.reindex(invalid_idx)

            valid_mask = has_open.reindex(close.index, fill_value=False)
        else:
            # No open data at all: use close-to-close
            oc = np.log(close / close.shift(1))
            valid_mask = pd.Series(False, index=close.index)

        oc_frames[ticker] = oc.dropna()
        mask_frames[ticker] = valid_mask

    if not oc_frames:
        return pd.DataFrame(), pd.DataFrame()

    jp_oc = pd.DataFrame(oc_frames)
    jp_oc.index = pd.to_datetime(jp_oc.index).tz_localize(None)
    jp_oc = jp_oc.sort_index()

    valid_mask = pd.DataFrame(mask_frames)
    valid_mask.index = pd.to_datetime(valid_mask.index).tz_localize(None)
    valid_mask = valid_mask.sort_index()

    # Forward-fill short gaps (up to 5 days) for illiquid ETFs
    jp_oc = _handle_missing(jp_oc, max_consec=5)

    return jp_oc, valid_mask


def _handle_missing(df: pd.DataFrame, max_consec: int = 5) -> pd.DataFrame:
    """Forward-fill NaN gaps up to max_consec consecutive days."""
    return df.ffill(limit=max_consec)


def align_us_jp(
    us_returns: pd.DataFrame, jp_oc: pd.DataFrame
) -> tuple:
    """
    Align US and JP return series for the backtest.

    The lead-lag structure:
      - Signal X[t]   = US close-to-close return on US trading day t
      - Target Y[t+1] = JP open-to-close return on the NEXT JP trading day after t

    For training correlation matrix:
      - Use contemporaneous pairs (r_US[t], r_JP[t]) on dates both markets traded.

    Returns:
        us_aligned:    DataFrame (T, 11) - US returns on shared trading dates
        jp_contemp:    DataFrame (T, 17) - JP o/c returns on same date (for Σ_data)
        jp_next:       DataFrame (T, 17) - JP o/c returns on NEXT JP day after each US date (for PnL)
        shared_dates:  DatetimeIndex of shared US+JP trading dates
    """
    # Find dates where both markets have data
    us_dates = us_returns.index
    jp_dates = jp_oc.index

    # Inner join on date
    shared = us_dates.intersection(jp_dates)
    shared = shared.sort_values()

    us_aligned = us_returns.reindex(shared)
    jp_contemp = jp_oc.reindex(shared)

    # Build jp_next: for each date in shared, find the NEXT JP trading day
    jp_dates_sorted = jp_dates.sort_values()

    def next_jp_date(d: pd.Timestamp) -> pd.Timestamp:
        future = jp_dates_sorted[jp_dates_sorted > d]
        if len(future) == 0:
            return pd.NaT
        return future[0]

    next_dates = pd.Series(
        [next_jp_date(d) for d in shared], index=shared, dtype="datetime64[ns]"
    )

    # Build jp_next by looking up returns on those next dates
    valid_next = next_dates.dropna()
    jp_next = pd.DataFrame(index=shared, columns=JP_TICKERS, dtype=float)

    for curr_date, next_date in valid_next.items():
        if next_date in jp_oc.index:
            jp_next.loc[curr_date] = jp_oc.loc[next_date].values

    jp_next = jp_next.astype(float)

    # Drop rows with no jp_next data (e.g., last date in series)
    valid_rows = jp_next.notna().any(axis=1)
    us_aligned = us_aligned.loc[valid_rows]
    jp_contemp = jp_contemp.loc[valid_rows]
    jp_next = jp_next.loc[valid_rows]

    print(
        f"  Aligned: {len(us_aligned)} trading days "
        f"from {us_aligned.index[0].date()} to {us_aligned.index[-1].date()}"
    )
    return us_aligned, jp_contemp, jp_next


def build_combined_return_matrix(
    us_returns: pd.DataFrame, jp_returns: pd.DataFrame
) -> pd.DataFrame:
    """
    Concatenate US (11 cols) + JP (17 cols) → 28-column combined matrix.
    Columns: US tickers first, then JP tickers.
    Rows: shared trading dates.
    """
    combined = pd.concat([us_returns, jp_returns], axis=1)
    combined = combined.dropna(how="all")
    return combined
