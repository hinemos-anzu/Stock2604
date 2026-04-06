# model/prior.py
# Build the structural prior correlation matrix Σ_prior from 3 economic factors:
#   f1: Global factor (all sectors)
#   f2: Country factor (US vs Japan)
#   f3: Style factor (Cyclical vs Defensive)

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    US_TICKERS, JP_TICKERS, N_TOTAL,
    CYCLICAL_US, DEFENSIVE_US, CYCLICAL_JP, DEFENSIVE_JP,
)

ALL_TICKERS = US_TICKERS + JP_TICKERS  # canonical order: US first, then JP
N_US = len(US_TICKERS)
N_JP = len(JP_TICKERS)


def get_asset_order() -> list:
    """Canonical ordering: US tickers (0..10), JP tickers (11..27)."""
    return ALL_TICKERS.copy()


def build_factor_loading_matrix() -> np.ndarray:
    """
    Returns F: shape (28, 3) for the lead-lag joint matrix context.

    The joint matrix is [r_US[t], r_JP[t+1]]: US returns today and JP returns tomorrow.
    In this context, positive US returns TODAY predict positive JP returns TOMORROW
    (global spillover), so the prior cross-block Σ_YX must be POSITIVE.

    Column 0 (Global):  all sectors equally weighted (+1/√28)
                        US global factor today → JP global factor tomorrow
    Column 1 (Style):   cyclical = +1/√n_cyc (SAME sign in US and JP)
                        defensive = -1/√n_def (SAME sign in US and JP)
                        Cyclical US sectors predict cyclical JP sectors
    Column 2 (Country): US-only factor (JP = 0)
                        US country-specific news does not spill to JP
                        Helps distinguish within-US variation

    This ensures the cross-block Σ_YX_prior = F[jp,:] @ F[us,:]^T is
    positive for matched-style pairs and mildly positive overall.
    """
    # Factor 1: Global (all positive)
    f1 = np.ones(N_TOTAL) / np.sqrt(N_TOTAL)

    # Factor 2: Style (SAME direction for US and JP to encode lead-lag spillover)
    cyclical_all = set(CYCLICAL_US + CYCLICAL_JP)
    defensive_all = set(DEFENSIVE_US + DEFENSIVE_JP)
    n_cyc = len(cyclical_all)
    n_def = len(defensive_all)

    f2 = np.zeros(N_TOTAL)
    for i, t in enumerate(ALL_TICKERS):
        if t in cyclical_all:
            f2[i] = +1.0 / np.sqrt(n_cyc)
        elif t in defensive_all:
            f2[i] = -1.0 / np.sqrt(n_def)

    # Factor 3: US-country factor (US only, JP = 0)
    # Captures within-US variation that doesn't spill to JP
    f3 = np.concatenate([
        np.full(N_US, +1.0 / np.sqrt(N_US)),
        np.zeros(N_JP),
    ])

    F = np.column_stack([f1, f2, f3])  # (28, 3)
    return F


def build_prior_correlation_matrix() -> np.ndarray:
    """
    Σ_prior = F @ F^T, normalized so diagonal = 1.

    This yields a rank-3 positive semidefinite matrix encoding:
    - Global co-movement
    - US vs Japan divergence
    - Cyclical vs Defensive divergence

    Returns: (28, 28) correlation matrix with diagonal = 1.
    """
    F = build_factor_loading_matrix()
    S = F @ F.T  # (28, 28)

    # Normalize diagonal to 1 (convert to correlation)
    d = np.sqrt(np.diag(S))
    d = np.where(d < 1e-10, 1.0, d)
    S_corr = S / np.outer(d, d)

    # Ensure exact symmetry and clip to [-1, 1]
    S_corr = (S_corr + S_corr.T) / 2.0
    np.fill_diagonal(S_corr, 1.0)
    S_corr = np.clip(S_corr, -1.0, 1.0)

    return S_corr


if __name__ == "__main__":
    S = build_prior_correlation_matrix()
    print("Σ_prior shape:", S.shape)
    print("Diagonal (should all be 1.0):", np.diag(S))
    eigvals = np.linalg.eigvalsh(S)
    print("Min eigenvalue (should be >= 0):", eigvals.min())
    print("Rank (non-zero eigenvalues):", (eigvals > 1e-8).sum())
    print("\nUS-US block (top-left 11x11) avg off-diag:", np.mean(S[:11, :11][np.triu_indices(11, k=1)]))
    print("JP-JP block (bottom-right 17x17) avg off-diag:", np.mean(S[11:, 11:][np.triu_indices(17, k=1)]))
    print("US-JP cross block avg:", np.mean(np.abs(S[:11, 11:])))
