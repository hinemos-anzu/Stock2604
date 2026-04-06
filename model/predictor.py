# model/predictor.py
# Low-rank linear predictor for Japan sector returns given US sector returns.
#
# Mathematical formulation:
#   Given joint correlation matrix Σ_reg (28x28), partitioned as:
#     Σ_XX: US-US (11x11)
#     Σ_YX: JP-US (17x11)
#   The conditional mean predictor is:
#     Ŷ = Σ_YX_lr @ pinv(Σ_XX_lr) @ X
#   where Σ_XX_lr and Σ_YX_lr are low-rank approximations from top-K PCs.

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import N_US, N_JP, K_COMPONENTS
from model.pca import pca_decompose


def compute_prediction_matrix(
    sigma_reg: np.ndarray, k: int = K_COMPONENTS
) -> np.ndarray:
    """
    Compute the prediction matrix B = Σ_YX_lr @ pinv(Σ_XX_lr).
    Shape: (17, 11)

    Uses the factor structure directly for numerical stability:
        V_X = eigvecs[0:11, 0:k]    (11, k)
        V_Y = eigvecs[11:28, 0:k]   (17, k)
        Λ_K = eigvals[0:k]          (k,)

        Σ_XX_lr = V_X @ diag(Λ_K) @ V_X^T  → (11, 11)
        Σ_YX_lr = V_Y @ diag(Λ_K) @ V_X^T  → (17, 11)
        B = Σ_YX_lr @ pinv(Σ_XX_lr)         → (17, 11)

    Args:
        sigma_reg: (28, 28) regularized correlation matrix
        k:         number of principal components

    Returns:
        B: (17, 11) prediction matrix
    """
    eigvals, eigvecs = pca_decompose(sigma_reg)
    vals_k = eigvals[:k]          # (k,)
    vecs_k = eigvecs[:, :k]       # (28, k)

    V_X = vecs_k[:N_US, :]        # (11, k)
    V_Y = vecs_k[N_US:, :]        # (17, k)

    # Low-rank covariance blocks
    sigma_xx_lr = (V_X * vals_k) @ V_X.T   # (11, 11)
    sigma_yx_lr = (V_Y * vals_k) @ V_X.T   # (17, 11)

    # Prediction matrix via pseudo-inverse
    B = sigma_yx_lr @ np.linalg.pinv(sigma_xx_lr, rcond=1e-10)  # (17, 11)

    return B


def predict(B: np.ndarray, x_us: np.ndarray) -> np.ndarray:
    """
    Apply the prediction matrix to today's US returns.

    Args:
        B:    (17, 11) prediction matrix
        x_us: (11,) US sector returns

    Returns:
        y_hat: (17,) predicted JP sector returns for tomorrow
    """
    return B @ x_us
