# portfolio/constructor.py
# Convert predicted returns into long-short portfolio weights

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import TOP_N_LONG, TOP_N_SHORT


def signal_to_weights_zscore(y_pred: np.ndarray) -> np.ndarray:
    """
    Z-score weighted long-short portfolio.

    weights = (y_pred - mean(y_pred)) / std(y_pred)
    weights /= sum(|weights|)    → unit gross exposure

    Automatically dollar-neutral (mean-centered).

    Args:
        y_pred: (N,) predicted returns, may contain NaN (treated as 0)

    Returns:
        weights: (N,) array, sum ≈ 0, sum(|weights|) = 1.0
    """
    w = np.where(np.isnan(y_pred), 0.0, y_pred)
    std = np.std(w)
    if std < 1e-10:
        return np.zeros_like(w)
    w = (w - np.mean(w)) / std
    gross = np.sum(np.abs(w))
    if gross < 1e-10:
        return np.zeros_like(w)
    return w / gross


def signal_to_weights_rank(
    y_pred: np.ndarray,
    top_n_long: int = TOP_N_LONG,
    top_n_short: int = TOP_N_SHORT,
) -> np.ndarray:
    """
    Rank-based long-short: equal weight in top-N long, bottom-N short.

    Args:
        y_pred:      (N,) predicted returns
        top_n_long:  number of sectors to go long
        top_n_short: number of sectors to go short

    Returns:
        weights: (N,) array summing to 0
    """
    n = len(y_pred)
    # Replace NaN with median so they don't dominate
    valid_mask = ~np.isnan(y_pred)
    if valid_mask.sum() < top_n_long + top_n_short:
        return np.zeros(n)

    y_clean = np.where(np.isnan(y_pred), np.nanmedian(y_pred), y_pred)
    ranked = np.argsort(y_clean)  # ascending: lowest first

    weights = np.zeros(n)
    short_idx = ranked[:top_n_short]
    long_idx = ranked[-top_n_long:]

    weights[long_idx]  = +1.0 / top_n_long
    weights[short_idx] = -1.0 / top_n_short

    return weights
