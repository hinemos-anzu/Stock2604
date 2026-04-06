# baselines/plain_pca.py
# Plain PCA baseline: λ=1.0 (pure data, no prior regularization)

import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from backtest.engine import run_backtest


def run_plain_pca_backtest(
    us_returns: pd.DataFrame,
    jp_contemp: pd.DataFrame,
    jp_next: pd.DataFrame,
    k: int = 3,
    lookback: int = 252,
    burnin: int = 252,
) -> pd.DataFrame:
    """
    Plain PCA: λ=1.0 means Σ_reg = Σ_data (no prior).
    Uses an identity prior (no structural assumption) with full data weight.
    """
    # With lam=1.0, the prior has zero weight → use identity as dummy prior
    identity_prior = np.eye(28)

    return run_backtest(
        us_returns=us_returns,
        jp_contemp=jp_contemp,
        jp_next=jp_next,
        lam=1.0,
        k=k,
        lookback=lookback,
        burnin=burnin,
        sigma_prior=identity_prior,
        desc="Plain PCA (λ=1.0)",
    )
