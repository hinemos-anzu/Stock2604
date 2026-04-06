# data/synthetic.py
# Synthetic data generator for US-Japan sector returns simulation.
#
# Generates realistic stock return data incorporating:
#   - Factor structure (global, country, sector style)
#   - Lead-lag relationship: US returns predict next-day JP returns
#   - Realistic volatility levels (~1% daily std for individual sectors)
#   - Sector correlations consistent with historical patterns

import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    US_TICKERS, JP_TICKERS, N_US, N_JP, N_TOTAL,
    CYCLICAL_US, DEFENSIVE_US, CYCLICAL_JP, DEFENSIVE_JP,
)


def generate_synthetic_data(
    n_days: int = 2800,           # ~11 years of trading days
    start_date: str = "2015-01-04",
    seed: int = 42,
    lead_lag_strength: float = 0.35,  # strength of US→JP lead-lag signal
    annual_return_us: float = 0.10,   # mild US drift
    annual_return_jp: float = 0.06,   # mild JP drift
) -> tuple:
    """
    Generate synthetic US and JP sector returns with embedded lead-lag structure.

    The data generation model:
        z_t = [market_t, country_t, style_t, idio_US_t (11), idio_JP_t (17)]

        US returns[t] = B_US @ common_factors_t + idio_US_t
        JP returns[t] = α * US_returns[t-1] + B_JP @ common_factors_t + idio_JP_t

    where α encodes the cross-market lead-lag predictability.

    Returns:
        us_returns:  DataFrame (n_days, 11) - US close-to-close log returns
        jp_oc:       DataFrame (n_days, 17) - JP open-to-close log returns
        trading_dates: DatetimeIndex
    """
    rng = np.random.default_rng(seed)

    # Generate business-day trading dates
    all_dates = pd.bdate_range(start=start_date, periods=n_days + 50)
    # Simulate some JP holidays (remove ~3% of dates from JP calendar)
    us_dates = all_dates[:n_days]
    jp_holiday_mask = rng.random(n_days) < 0.03
    jp_dates = us_dates[~jp_holiday_mask]

    # ── Factor definitions ────────────────────────────────────────────────
    ALL_TICKERS = US_TICKERS + JP_TICKERS

    # Sector style assignments (cyclical=+1, defensive=-1)
    cyclical_set = set(CYCLICAL_US + CYCLICAL_JP)
    style_sign = np.array([+1 if t in cyclical_set else -1 for t in ALL_TICKERS])

    # Country sign: US=+1, JP=-1
    country_sign = np.array([+1] * N_US + [-1] * N_JP)

    # Factor loadings (28 x 3): [global, country, style]
    B = np.column_stack([
        np.ones(N_TOTAL) * 0.7,           # global factor (high loading)
        country_sign * 0.4,                # country factor
        style_sign * 0.3,                  # style factor
    ])

    # ── Daily Returns Simulation ──────────────────────────────────────────
    daily_drift_us = annual_return_us / 252
    daily_drift_jp = annual_return_jp / 252

    # Factor volatilities (daily)
    factor_vol = np.array([0.008, 0.005, 0.004])   # global, country, style

    # Idiosyncratic volatility (daily)
    idio_vol_us = 0.008
    idio_vol_jp = 0.007

    T = n_days + 1  # extra day for t-1 indexing

    # Generate common factors
    factors = rng.standard_normal((T, 3)) * factor_vol[None, :]  # (T, 3)

    # Generate idiosyncratic noise
    idio = rng.standard_normal((T, N_TOTAL))
    idio[:, :N_US]  *= idio_vol_us
    idio[:, N_US:]  *= idio_vol_jp

    # US returns: factor-driven + idiosyncratic
    us_ret_raw = factors @ B[:N_US, :].T + idio[:, :N_US]  # (T, 11)
    us_ret_raw += daily_drift_us

    # JP open-to-close returns:
    #   = lead_lag_strength * US_returns[t-1]    (lead-lag from yesterday's US)
    #   + factor component from today's factors  (same-day global factor)
    #   + idiosyncratic noise

    # Today's JP common factor exposure (smaller than US to reflect that JP already
    # incorporates some US information through overnight futures)
    jp_factor_component = factors @ B[N_US:, :].T * 0.6  # (T, 17)

    # Cross-market lead-lag: each JP sector is correlated with its closest US sector
    # Build JP-US sector mapping (index into US_TICKERS)
    jp_us_map = {
        "1615.T": "XLF",    # Banks → Financials
        "1617.T": "XLP",    # Foods → Consumer Staples
        "1618.T": "XLE",    # Energy → Energy
        "1619.T": "XLB",    # Construction → Materials
        "1620.T": "XLB",    # Chemicals → Materials
        "1621.T": "XLV",    # Pharmaceuticals → Health Care
        "1622.T": "XLY",    # Automobiles → Consumer Discretionary
        "1623.T": "XLB",    # Steel → Materials
        "1624.T": "XLI",    # Machinery → Industrials
        "1625.T": "XLK",    # Electric Appliances → Technology
        "1626.T": "XLK",    # IT → Technology
        "1627.T": "XLU",    # Utilities → Utilities
        "1628.T": "XLI",    # Transportation → Industrials
        "1629.T": "XLC",    # Trading → Communication
        "1630.T": "XLY",    # Retail → Consumer Discretionary
        "1631.T": "XLF",    # Financials → Financials
        "1632.T": "XLRE",   # Real Estate → Real Estate
    }
    us_idx = {t: i for i, t in enumerate(US_TICKERS)}
    jp_us_idx = np.array([us_idx[jp_us_map[t]] for t in JP_TICKERS])  # (17,)

    # JP returns: lead-lag + factor + noise
    jp_ret_raw = np.zeros((T, N_JP))
    for t in range(1, T):
        # Lead-lag component from yesterday's US returns
        lead_lag = lead_lag_strength * us_ret_raw[t - 1, jp_us_idx]
        # Also some cross-sector lead-lag (small)
        cross_ll = 0.15 * us_ret_raw[t - 1].mean()
        jp_ret_raw[t] = (
            lead_lag
            + cross_ll
            + jp_factor_component[t]
            + idio[t, N_US:]
            + daily_drift_jp
        )

    # ── Package into DataFrames ───────────────────────────────────────────
    us_returns = pd.DataFrame(
        us_ret_raw[1:],           # skip t=0 (no lag available)
        index=us_dates,
        columns=US_TICKERS,
    )

    # JP returns on the same trading calendar as US (approximate)
    jp_oc_full = pd.DataFrame(
        jp_ret_raw[1:],
        index=us_dates,
        columns=JP_TICKERS,
    )

    # Apply JP holiday mask: set holiday dates to NaN
    jp_oc_full.loc[us_dates[jp_holiday_mask]] = np.nan

    return us_returns, jp_oc_full


def load_or_generate(force_regenerate: bool = False) -> tuple:
    """
    Load synthetic data from cache or generate fresh.

    Returns:
        us_returns: DataFrame (T, 11)
        jp_oc:      DataFrame (T, 17)
    """
    cache_dir = Path(__file__).parent / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    us_cache = cache_dir / "synthetic_us.parquet"
    jp_cache = cache_dir / "synthetic_jp.parquet"

    if not force_regenerate and us_cache.exists() and jp_cache.exists():
        print("  Loading synthetic data from cache...")
        us_returns = pd.read_parquet(us_cache)
        jp_oc = pd.read_parquet(jp_cache)
        return us_returns, jp_oc

    print("  Generating synthetic data (n_days=2800, lead_lag_strength=0.35)...")
    us_returns, jp_oc = generate_synthetic_data(n_days=2800, seed=42)
    us_returns.to_parquet(us_cache)
    jp_oc.to_parquet(jp_cache)
    print(f"  Cached to {cache_dir}/")

    return us_returns, jp_oc
