# visualization/plots.py
# Plotting utilities for backtest results

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import US_TICKERS, JP_TICKERS
from backtest.metrics import compute_sharpe, compute_max_drawdown


def plot_cumulative_returns(
    returns_dict: dict,
    title: str = "Cumulative Returns: US-Japan Sector Lead-Lag Strategy",
    figsize: tuple = (14, 7),
) -> plt.Figure:
    """Cumulative return chart for all strategies."""
    fig, ax = plt.subplots(figsize=figsize)

    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12", "#9b59b6"]
    for (name, returns), color in zip(returns_dict.items(), colors):
        cum = (1.0 + returns).cumprod()
        sr = compute_sharpe(returns)
        label = f"{name} (SR={sr:.2f})"
        ax.plot(cum.index, cum.values, label=label, linewidth=1.8, color=color)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Cumulative Return (log scale)", fontsize=12)
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_drawdown(
    returns_dict: dict,
    figsize: tuple = (14, 5),
) -> plt.Figure:
    """Underwater chart (drawdown through time)."""
    fig, ax = plt.subplots(figsize=figsize)

    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12"]
    for (name, returns), color in zip(returns_dict.items(), colors):
        cum = (1.0 + returns).cumprod()
        rolling_max = cum.cummax()
        dd = (cum - rolling_max) / rolling_max * 100
        ax.plot(dd.index, dd.values, label=name, linewidth=1.5, color=color)
        ax.fill_between(dd.index, dd.values, 0, alpha=0.1, color=color)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Drawdown (%)", fontsize=13)
    ax.set_ylabel("Drawdown (%)", fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_prior_correlation_heatmap(
    sigma_prior: np.ndarray,
    asset_names: list,
    figsize: tuple = (14, 12),
) -> plt.Figure:
    """Annotated heatmap of Σ_prior."""
    fig, ax = plt.subplots(figsize=figsize)

    # Short labels
    short_names = [t.replace(".T", "").replace("XL", "") for t in asset_names]

    mask = np.zeros_like(sigma_prior, dtype=bool)
    sns.heatmap(
        sigma_prior,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        vmin=-1, vmax=1,
        xticklabels=short_names,
        yticklabels=short_names,
        linewidths=0.3,
        linecolor="gray",
        annot=False,
    )

    # Highlight blocks: US (0:11) and JP (11:28)
    ax.axhline(11, color="black", linewidth=2)
    ax.axvline(11, color="black", linewidth=2)

    ax.set_title("Structural Prior Correlation Matrix Σ_prior\n(US sectors 0-10, JP sectors 11-27)",
                 fontsize=12)
    fig.tight_layout()
    return fig


def plot_annual_returns_bar(
    returns_dict: dict,
    figsize: tuple = (14, 6),
) -> plt.Figure:
    """Annual return bar chart grouped by strategy."""
    # Collect annual returns by year
    all_years = set()
    annual = {}
    for name, returns in returns_dict.items():
        yearly = returns.groupby(returns.index.year).apply(
            lambda r: (1 + r).prod() - 1
        ) * 100
        annual[name] = yearly
        all_years.update(yearly.index.tolist())

    years = sorted(all_years)
    n_strats = len(returns_dict)
    x = np.arange(len(years))
    width = 0.8 / n_strats

    fig, ax = plt.subplots(figsize=figsize)
    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12"]
    for i, (name, yearly) in enumerate(annual.items()):
        vals = [yearly.get(y, 0.0) for y in years]
        offset = (i - n_strats / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=name,
               color=colors[i % len(colors)], alpha=0.8)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(years, rotation=45)
    ax.set_ylabel("Annual Return (%)", fontsize=11)
    ax.set_title("Annual Returns by Strategy", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def plot_rolling_sharpe(
    returns_dict: dict,
    window: int = 126,
    figsize: tuple = (14, 5),
) -> plt.Figure:
    """Rolling 6-month Sharpe ratio."""
    fig, ax = plt.subplots(figsize=figsize)

    colors = ["#2ecc71", "#3498db", "#e74c3c"]
    for (name, returns), color in zip(returns_dict.items(), colors):
        rolling_sr = (
            returns.rolling(window).mean()
            / returns.rolling(window).std()
            * np.sqrt(252)
        )
        ax.plot(rolling_sr.index, rolling_sr.values,
                label=name, linewidth=1.5, color=color)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"Rolling {window}-Day Sharpe Ratio", fontsize=13)
    ax.set_ylabel("Sharpe Ratio", fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_pca_explained_variance(
    eigvals: np.ndarray,
    k: int = 3,
    figsize: tuple = (8, 5),
) -> plt.Figure:
    """Scree plot with vertical line at K."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Left: eigenvalue magnitude
    ax = axes[0]
    ax.bar(range(1, len(eigvals) + 1), eigvals, color="#3498db", alpha=0.8)
    ax.axvline(k + 0.5, color="red", linestyle="--", linewidth=1.5,
               label=f"K={k}")
    ax.set_xlabel("Component")
    ax.set_ylabel("Eigenvalue")
    ax.set_title("Scree Plot")
    ax.legend()
    ax.set_xlim(0.5, min(15, len(eigvals)) + 0.5)

    # Right: cumulative explained variance
    ax2 = axes[1]
    cum_var = np.cumsum(eigvals) / np.sum(eigvals) * 100
    ax2.plot(range(1, len(eigvals) + 1), cum_var, marker="o",
             color="#2ecc71", linewidth=1.5)
    ax2.axvline(k + 0.5, color="red", linestyle="--", linewidth=1.5,
                label=f"K={k} ({cum_var[k-1]:.1f}%)")
    ax2.set_xlabel("Components")
    ax2.set_ylabel("Cumulative Variance (%)")
    ax2.set_title("Explained Variance")
    ax2.legend()
    ax2.set_xlim(0.5, min(15, len(eigvals)) + 0.5)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig
