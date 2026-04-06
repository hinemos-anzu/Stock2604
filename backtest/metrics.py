# backtest/metrics.py
# Performance measurement utilities

import numpy as np
import pandas as pd


def compute_sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized Sharpe ratio (risk-free rate = 0)."""
    if len(returns) == 0 or returns.std() < 1e-10:
        return 0.0
    return returns.mean() / returns.std() * np.sqrt(periods_per_year)


def compute_annual_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Compound annual growth rate."""
    if len(returns) == 0:
        return 0.0
    cum = (1.0 + returns).prod()
    n = len(returns)
    return cum ** (periods_per_year / n) - 1.0


def compute_max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown (negative value)."""
    if len(returns) == 0:
        return 0.0
    cum = (1.0 + returns).cumprod()
    rolling_max = cum.cummax()
    dd = (cum - rolling_max) / rolling_max
    return dd.min()


def compute_calmar_ratio(returns: pd.Series) -> float:
    """CAGR / |max drawdown|."""
    mdd = compute_max_drawdown(returns)
    if abs(mdd) < 1e-10:
        return 0.0
    return compute_annual_return(returns) / abs(mdd)


def compute_win_rate(returns: pd.Series) -> float:
    """Fraction of days with positive return."""
    if len(returns) == 0:
        return 0.0
    return (returns > 0).mean()


def full_performance_report(returns: pd.Series, strategy_name: str = "") -> pd.Series:
    """Bundle all metrics into a named Series."""
    metrics = {
        "Sharpe Ratio":          compute_sharpe(returns),
        "Annual Return (%)":     compute_annual_return(returns) * 100,
        "Max Drawdown (%)":      compute_max_drawdown(returns) * 100,
        "Calmar Ratio":          compute_calmar_ratio(returns),
        "Win Rate (%)":          compute_win_rate(returns) * 100,
        "Avg Daily Return (bps)": returns.mean() * 10000,
        "Volatility (Ann %)":    returns.std() * np.sqrt(252) * 100,
        "N Days":                len(returns),
    }
    return pd.Series(metrics, name=strategy_name)


def compare_strategies(results_dict: dict) -> pd.DataFrame:
    """
    Takes {strategy_name: daily_returns_series} and returns
    a comparison DataFrame with metrics as rows, strategies as columns.
    """
    reports = {
        name: full_performance_report(ret, name)
        for name, ret in results_dict.items()
    }
    return pd.DataFrame(reports)
