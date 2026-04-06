# model/regularizer.py
# Subspace-regularized covariance estimation:
#   Σ_reg = (1 - λ) * Σ_prior + λ * Σ_data

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import LAMBDA, N_TOTAL


def compute_sample_correlation(returns_window: np.ndarray) -> np.ndarray:
    """
    Compute the sample correlation matrix from a (T x 28) return window.

    Args:
        returns_window: (T, 28) array of returns (US first, then JP)

    Returns:
        (28, 28) sample correlation matrix
    """
    T, N = returns_window.shape
    assert N == N_TOTAL, f"Expected {N_TOTAL} assets, got {N}"

    # Demean
    mu = np.nanmean(returns_window, axis=0)
    centered = returns_window - mu

    # Standard deviations, with floor to avoid division by zero
    stds = np.nanstd(centered, axis=0, ddof=1)
    stds = np.where(stds < 1e-10, 1.0, stds)

    # Standardize
    standardized = centered / stds

    # Sample correlation (handle NaN by replacing with 0 in the dot product)
    # Use nanmean-based approach for robustness
    valid = (~np.isnan(standardized)).astype(float)
    standardized = np.nan_to_num(standardized, nan=0.0)

    n_valid = valid.T @ valid  # (N, N) count of co-valid observations
    corr = (standardized.T @ standardized) / np.maximum(n_valid, 1.0)

    # Ensure diagonal = 1 and symmetry
    np.fill_diagonal(corr, 1.0)
    corr = (corr + corr.T) / 2.0
    corr = np.clip(corr, -1.0, 1.0)

    return corr


def regularize_correlation(
    sigma_data: np.ndarray,
    sigma_prior: np.ndarray,
    lam: float = LAMBDA,
) -> np.ndarray:
    """
    Blend prior and data correlation matrices:
        Σ_reg = (1 - λ) * Σ_prior + λ * Σ_data

    With λ=0.10: 90% prior structure, 10% empirical data.

    Args:
        sigma_data:  (28, 28) sample correlation matrix
        sigma_prior: (28, 28) structural prior correlation matrix
        lam:         data weight in [0, 1]

    Returns:
        (28, 28) regularized correlation matrix
    """
    sigma_reg = (1.0 - lam) * sigma_prior + lam * sigma_data

    # Enforce symmetry and unit diagonal
    sigma_reg = (sigma_reg + sigma_reg.T) / 2.0
    np.fill_diagonal(sigma_reg, 1.0)
    sigma_reg = np.clip(sigma_reg, -1.0, 1.0)

    return sigma_reg
