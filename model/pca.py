# model/pca.py
# PCA decomposition and low-rank approximation of the regularized correlation matrix

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import K_COMPONENTS


def pca_decompose(sigma_reg: np.ndarray) -> tuple:
    """
    Eigendecomposition of a symmetric matrix using np.linalg.eigh.
    Returns eigenvalues in DESCENDING order.

    Args:
        sigma_reg: (N, N) symmetric positive semidefinite matrix

    Returns:
        eigvals: (N,) descending eigenvalues (clipped to >= 0)
        eigvecs: (N, N) corresponding eigenvectors (columns)
    """
    eigvals, eigvecs = np.linalg.eigh(sigma_reg)

    # eigh returns ascending order → reverse
    eigvals = eigvals[::-1].copy()
    eigvecs = eigvecs[:, ::-1].copy()

    # Clip negative eigenvalues (numerical noise)
    eigvals = np.maximum(eigvals, 0.0)

    return eigvals, eigvecs


def low_rank_approximation(sigma_reg: np.ndarray, k: int = K_COMPONENTS) -> np.ndarray:
    """
    Reconstruct Σ using only the top-K eigenpairs:
        Σ_lr = V_K @ diag(Λ_K) @ V_K^T

    Args:
        sigma_reg: (N, N) matrix to decompose
        k:         number of components to retain

    Returns:
        (N, N) low-rank approximation
    """
    eigvals, eigvecs = pca_decompose(sigma_reg)
    V_k = eigvecs[:, :k]       # (N, k)
    L_k = eigvals[:k]           # (k,)

    sigma_lr = (V_k * L_k) @ V_k.T  # (N, N)
    return sigma_lr


def explained_variance_ratio(eigvals: np.ndarray, k: int = K_COMPONENTS) -> float:
    """Fraction of total variance captured by top-K components."""
    total = eigvals.sum()
    if total < 1e-15:
        return 0.0
    return eigvals[:k].sum() / total
