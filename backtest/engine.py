# backtest/engine.py
# Rolling-window backtesting engine

import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import LOOKBACK, BURNIN, LAMBDA, K_COMPONENTS, N_US, N_JP, N_TOTAL
from model.prior import build_prior_correlation_matrix
from model.regularizer import compute_sample_correlation, regularize_correlation
from model.predictor import compute_prediction_matrix, predict
from portfolio.constructor import signal_to_weights_zscore


def run_backtest(
    us_returns: pd.DataFrame,
    jp_contemp: pd.DataFrame,
    jp_next: pd.DataFrame,
    lam: float = LAMBDA,
    k: int = K_COMPONENTS,
    lookback: int = LOOKBACK,
    burnin: int = BURNIN,
    portfolio_fn=None,
    sigma_prior: np.ndarray = None,
    desc: str = "Backtesting",
) -> pd.DataFrame:
    """
    Rolling-window backtest of the subspace-regularized PCA strategy.

    Args:
        us_returns:   (T, 11) US close-to-close returns
        jp_contemp:   (T, 17) JP open-to-close returns (same date, for Σ_data)
        jp_next:      (T, 17) JP open-to-close returns (NEXT day, for PnL)
        lam:          regularization parameter λ
        k:            number of PCA components
        lookback:     rolling window length
        burnin:       warmup days before first trade
        portfolio_fn: function mapping signal (17,) -> weights (17,)
        sigma_prior:  precomputed prior correlation matrix; built if None
        desc:         progress bar label

    Returns:
        results: DataFrame with columns [date, gross_return]
    """
    if portfolio_fn is None:
        portfolio_fn = signal_to_weights_zscore

    if sigma_prior is None:
        sigma_prior = build_prior_correlation_matrix()

    # Build combined return matrix for LEAD-LAG prediction:
    #   US[t] (11 cols) + JP_NEXT[t] (17 cols, = JP returns on day t+1)
    #
    # This captures the cross-time covariance:
    #   Σ_YX = Cov(r_JP[t+1], r_US[t])
    # which directly encodes the lead-lag predictive relationship.
    #
    # Using jp_contemp (same-day JP) would only capture within-day
    # global factor correlation, NOT the lead-lag cross-day signal.
    combined = pd.concat([us_returns, jp_next], axis=1)
    combined_vals = combined.values  # (T, 28)

    T = len(combined)
    start_idx = max(lookback, burnin)

    dates = []
    gross_returns = []

    for t in tqdm(range(start_idx, T - 1), desc=desc, ncols=80):
        # Rolling window for covariance estimation
        window = combined_vals[t - lookback : t]  # (lookback, 28)

        # Skip if too many NaNs in window
        nan_frac = np.isnan(window).mean()
        if nan_frac > 0.3:
            continue

        # Replace NaN with 0 for covariance estimation
        window_clean = np.nan_to_num(window, nan=0.0)

        # Step 1: Sample correlation matrix
        sigma_data = compute_sample_correlation(window_clean)

        # Step 2: Regularize with prior
        sigma_reg = regularize_correlation(sigma_data, sigma_prior, lam)

        # Step 3: Compute prediction matrix B (17 x 11)
        try:
            B = compute_prediction_matrix(sigma_reg, k)
        except np.linalg.LinAlgError:
            continue

        # Step 4: Today's US returns as signal
        x_t = us_returns.iloc[t].values  # (11,)
        if np.any(np.isnan(x_t)):
            x_t = np.nan_to_num(x_t, nan=0.0)

        # Step 5: Predicted JP returns
        y_hat = predict(B, x_t)  # (17,)

        # Step 6: Portfolio weights
        weights = portfolio_fn(y_hat)  # (17,)

        # Step 7: Realized PnL from NEXT day JP returns
        r_next = jp_next.iloc[t].values  # (17,)

        # If JP return is NaN, exclude that sector (set weight to 0)
        nan_jp = np.isnan(r_next)
        if nan_jp.any():
            weights = weights.copy()
            weights[nan_jp] = 0.0
            gross_exp = np.sum(np.abs(weights))
            if gross_exp > 1e-10:
                weights = weights / gross_exp  # re-normalize
            r_next = np.nan_to_num(r_next, nan=0.0)

        pnl = weights @ r_next

        dates.append(combined.index[t])
        gross_returns.append(pnl)

    results = pd.DataFrame({
        "date": dates,
        "gross_return": gross_returns,
    }).set_index("date")

    return results
