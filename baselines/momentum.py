# baselines/momentum.py
# Cross-sectional momentum baseline on Japanese sectors

import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from portfolio.constructor import signal_to_weights_zscore


def run_momentum_backtest(
    jp_contemp: pd.DataFrame,
    jp_next: pd.DataFrame,
    lookback_mom: int = 20,
    burnin: int = 252,
) -> pd.DataFrame:
    """
    Cross-sectional momentum: rank JP sectors by past cumulative return.
    Long recent winners, short recent losers. No US signal used.

    Args:
        jp_contemp:   (T, 17) JP open-to-close returns (historical)
        jp_next:      (T, 17) JP open-to-close returns (next day, for PnL)
        lookback_mom: look-back window for momentum signal (in days)
        burnin:       warm-up period before first trade

    Returns:
        results: DataFrame with columns [gross_return]
    """
    T = len(jp_contemp)
    start_idx = max(lookback_mom, burnin)

    dates = []
    gross_returns = []

    for t in tqdm(range(start_idx, T - 1), desc="Momentum", ncols=80):
        # Momentum signal: cumulative past return over lookback window
        window = jp_contemp.iloc[t - lookback_mom : t]  # (lookback_mom, 17)
        signal = window.sum(axis=0).values  # (17,) cumulative return

        # Replace NaN with median
        signal = np.where(np.isnan(signal), np.nanmedian(signal), signal)

        # Portfolio weights
        weights = signal_to_weights_zscore(signal)

        # Realized PnL
        r_next = jp_next.iloc[t].values  # (17,)
        nan_jp = np.isnan(r_next)
        if nan_jp.any():
            weights = weights.copy()
            weights[nan_jp] = 0.0
            gross_exp = np.sum(np.abs(weights))
            if gross_exp > 1e-10:
                weights = weights / gross_exp
            r_next = np.nan_to_num(r_next, nan=0.0)

        pnl = weights @ r_next

        dates.append(jp_contemp.index[t])
        gross_returns.append(pnl)

    results = pd.DataFrame({
        "date": dates,
        "gross_return": gross_returns,
    }).set_index("date")

    return results
