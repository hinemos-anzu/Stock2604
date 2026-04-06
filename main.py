#!/usr/bin/env python3
"""
main.py
=======
US-Japan Sector Lead-Lag Investment Strategy
Using Subspace-Regularized Principal Component Analysis

Based on:
  "部分空間正則化付き主成分分析を用いた日米業種リードラグ投資戦略"
  JSAI SIG-FIN 第36回, 2026, FIN-036 (Nakagawa et al.)

Usage:
  python main.py [--mode synthetic|live]

  synthetic (default): Use generated data with embedded lead-lag signal
  live:                Try to download real market data via yfinance

Outputs (saved to output/):
  - performance_metrics.csv   : strategy comparison table
  - lambda_sensitivity.csv    : λ sensitivity analysis
  - cumulative_returns.png    : cumulative return chart
  - drawdowns.png             : drawdown chart
  - annual_returns.png        : annual return bar chart
  - rolling_sharpe.png        : rolling Sharpe ratio
  - prior_heatmap.png         : Σ_prior correlation matrix
  - pca_scree.png             : PCA scree plot
"""

import sys
import warnings
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

from config import (
    US_TICKERS, JP_TICKERS, START_DATE, END_DATE,
    LAMBDA, K_COMPONENTS, LOOKBACK, BURNIN, OUTPUT_DIR,
)
from model.prior import build_prior_correlation_matrix, get_asset_order
from model.regularizer import compute_sample_correlation, regularize_correlation
from model.pca import pca_decompose, explained_variance_ratio
from data.preprocessor import align_us_jp, build_combined_return_matrix
from backtest.engine import run_backtest
from backtest.metrics import compare_strategies, full_performance_report
from baselines.plain_pca import run_plain_pca_backtest
from baselines.momentum import run_momentum_backtest
from visualization.plots import (
    plot_cumulative_returns,
    plot_drawdown,
    plot_prior_correlation_heatmap,
    plot_annual_returns_bar,
    plot_rolling_sharpe,
    plot_pca_explained_variance,
)


def load_data(mode: str) -> tuple:
    """
    Load US and JP return data.

    Returns:
        us_aligned: (T, 11) US close-to-close returns
        jp_contemp: (T, 17) JP open-to-close returns (same date)
        jp_next:    (T, 17) JP open-to-close returns (next JP trading day)
    """
    if mode == "live":
        from data.downloader import load_or_download
        from data.preprocessor import compute_us_returns, compute_jp_returns

        print("  Downloading live data via yfinance...")
        raw_us = load_or_download(US_TICKERS, START_DATE, END_DATE)
        raw_jp = load_or_download(JP_TICKERS, START_DATE, END_DATE)

        us_ret = compute_us_returns(raw_us)
        jp_oc, _ = compute_jp_returns(raw_jp)

        if us_ret.empty or jp_oc.empty:
            print("  Live download failed. Falling back to synthetic data.")
            mode = "synthetic"
        else:
            us_aligned, jp_contemp, jp_next = align_us_jp(us_ret, jp_oc)
            return us_aligned, jp_contemp, jp_next

    # Synthetic mode
    from data.synthetic import load_or_generate
    print("  Using synthetic data (simulated lead-lag structure)...")
    us_returns, jp_oc = load_or_generate()

    # For synthetic data, jp_oc is already aligned with us_returns date index.
    # We need to construct jp_next = jp_oc shifted one day forward.
    us_aligned, jp_contemp, jp_next = align_us_jp(us_returns, jp_oc)
    return us_aligned, jp_contemp, jp_next


def main():
    parser = argparse.ArgumentParser(description="US-Japan Lead-Lag Strategy Backtest")
    parser.add_argument("--mode", choices=["synthetic", "live"], default="synthetic",
                        help="Data source: synthetic (default) or live (yfinance)")
    parser.add_argument("--lambda_val", type=float, default=LAMBDA,
                        help=f"Regularization parameter λ (default: {LAMBDA})")
    parser.add_argument("--k", type=int, default=K_COMPONENTS,
                        help=f"Number of PCA components (default: {K_COMPONENTS})")
    args = parser.parse_args()

    lam = args.lambda_val
    k = args.k
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)

    print("=" * 65)
    print("US-Japan Sector Lead-Lag Strategy: Subspace-Regularized PCA")
    print("=" * 65)
    print(f"Mode: {args.mode} | λ={lam} | K={k} | Lookback={LOOKBACK}")

    # ── Step 1: Load Data ──────────────────────────────────────────────────
    print("\nStep 1: Loading data...")
    us_aligned, jp_contemp, jp_next = load_data(args.mode)
    print(f"  US: {us_aligned.shape} | JP contemp: {jp_contemp.shape} | JP next: {jp_next.shape}")
    print(f"  Period: {us_aligned.index[0].date()} → {us_aligned.index[-1].date()}")

    # Data summary
    print("\n  JP ETF data coverage (non-NaN %):")
    coverage = (~jp_contemp.isna()).mean() * 100
    for ticker, cov in coverage.items():
        flag = " [LOW]" if cov < 70 else ""
        print(f"    {ticker}: {cov:.1f}%{flag}")

    # ── Step 2: Prior Correlation Matrix ──────────────────────────────────
    print("\nStep 2: Building structural prior correlation matrix Σ_prior...")
    sigma_prior = build_prior_correlation_matrix()
    eigvals_prior, _ = pca_decompose(sigma_prior)
    print(f"  Shape: {sigma_prior.shape}, Rank: {(eigvals_prior > 1e-8).sum()}")
    print(f"  Eigenvalues (top 5): {eigvals_prior[:5].round(4)}")

    asset_names = get_asset_order()
    fig_prior = plot_prior_correlation_heatmap(sigma_prior, asset_names)
    fig_prior.savefig(output_dir / "prior_heatmap.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: prior_heatmap.png")

    # ── Step 3: Compute sample Σ_data (diagnostic) ────────────────────────
    print("\nStep 3: Diagnostic – sample vs regularized correlation matrix...")
    # Use the lead-lag joint matrix (US today, JP tomorrow) for diagnostics
    combined = build_combined_return_matrix(us_aligned, jp_next)
    sample_window = np.nan_to_num(combined.iloc[-LOOKBACK:].values, nan=0.0)
    sigma_data_diag = compute_sample_correlation(sample_window)
    sigma_reg_diag = regularize_correlation(sigma_data_diag, sigma_prior, lam)
    eigvals_reg, _ = pca_decompose(sigma_reg_diag)
    ev_ratio = explained_variance_ratio(eigvals_reg, k)
    print(f"  Explained variance (K={k}): {ev_ratio:.1%}")
    print(f"  Top-{k} eigenvalues of Σ_reg: {eigvals_reg[:k].round(4)}")

    fig_scree = plot_pca_explained_variance(eigvals_reg, k=k)
    fig_scree.savefig(output_dir / "pca_scree.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: pca_scree.png")

    # ── Step 4: Main Strategy ─────────────────────────────────────────────
    print(f"\nStep 4: Running Subspace-Regularized PCA (λ={lam}, K={k})...")
    results_main = run_backtest(
        us_aligned, jp_contemp, jp_next,
        lam=lam, k=k,
        lookback=LOOKBACK, burnin=BURNIN,
        sigma_prior=sigma_prior,
        desc=f"Subspace-Reg PCA (λ={lam})",
    )
    print(f"  Trading days in backtest: {len(results_main)}")

    # ── Step 5: Baselines ─────────────────────────────────────────────────
    print("\nStep 5: Running baseline strategies...")

    results_pca = run_plain_pca_backtest(
        us_aligned, jp_contemp, jp_next,
        k=k, lookback=LOOKBACK, burnin=BURNIN,
    )

    results_mom = run_momentum_backtest(
        jp_contemp, jp_next,
        lookback_mom=20, burnin=BURNIN,
    )

    # ── Step 6: Performance Metrics ───────────────────────────────────────
    print("\nStep 6: Performance metrics...")
    all_returns = {
        f"Subspace-Reg PCA (λ={lam})": results_main["gross_return"],
        "Plain PCA (λ=1.0)":           results_pca["gross_return"],
        "Momentum (20d)":              results_mom["gross_return"],
    }

    comparison = compare_strategies(all_returns)
    print("\n" + "=" * 70)
    print("STRATEGY COMPARISON")
    print("=" * 70)
    print(comparison.to_string(float_format=lambda x: f"{x:.4f}"))
    print("=" * 70)
    comparison.to_csv(output_dir / "performance_metrics.csv")
    print(f"  Saved: performance_metrics.csv")

    # ── Step 7: Lambda Sensitivity ────────────────────────────────────────
    print("\nStep 7: Lambda sensitivity (λ ∈ {0.05, 0.10, 0.20, 0.50, 1.0})...")
    lambda_results = {}
    for lam_test in [0.05, 0.10, 0.20, 0.50, 1.0]:
        res = run_backtest(
            us_aligned, jp_contemp, jp_next,
            lam=lam_test, k=k,
            lookback=LOOKBACK, burnin=BURNIN,
            sigma_prior=sigma_prior,
            desc=f"  λ={lam_test}",
        )
        lambda_results[f"λ={lam_test}"] = res["gross_return"]

    lambda_comp = compare_strategies(lambda_results)
    sharpe_row = lambda_comp.loc["Sharpe Ratio"]
    print("\n  Sharpe Ratio by λ:")
    for col, sr in sharpe_row.items():
        marker = " ◀ paper setting" if col == "λ=0.1" else ""
        print(f"    {col}: {sr:.4f}{marker}")
    lambda_comp.to_csv(output_dir / "lambda_sensitivity.csv")
    print(f"  Saved: lambda_sensitivity.csv")

    # ── Step 8: Visualizations ────────────────────────────────────────────
    print("\nStep 8: Generating visualizations...")

    fig_cum = plot_cumulative_returns(all_returns)
    fig_cum.savefig(output_dir / "cumulative_returns.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: cumulative_returns.png")

    fig_dd = plot_drawdown(all_returns)
    fig_dd.savefig(output_dir / "drawdowns.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: drawdowns.png")

    fig_bar = plot_annual_returns_bar(all_returns)
    fig_bar.savefig(output_dir / "annual_returns.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: annual_returns.png")

    fig_rs = plot_rolling_sharpe(all_returns)
    fig_rs.savefig(output_dir / "rolling_sharpe.png", dpi=150, bbox_inches="tight")
    print(f"  Saved: rolling_sharpe.png")

    # ── Step 9: Final Summary ─────────────────────────────────────────────
    key = f"Subspace-Reg PCA (λ={lam})"
    main_sr   = comparison.loc["Sharpe Ratio", key]
    main_ret  = comparison.loc["Annual Return (%)", key]
    main_mdd  = comparison.loc["Max Drawdown (%)", key]
    plain_sr  = comparison.loc["Sharpe Ratio", "Plain PCA (λ=1.0)"]
    mom_sr    = comparison.loc["Sharpe Ratio", "Momentum (20d)"]

    print("\n" + "=" * 65)
    print("FINAL RESULTS SUMMARY")
    print("=" * 65)
    print(f"Strategy:       Subspace-Regularized PCA (λ={lam}, K={k})")
    print(f"Data:           {args.mode}")
    print(f"Period:         {us_aligned.index[0].date()} → {us_aligned.index[-1].date()}")
    print(f"─" * 65)
    print(f"Sharpe Ratio:   {main_sr:.3f}  (paper target: ~2.22)")
    print(f"Annual Return:  {main_ret:.2f}%  (paper target: ~23.8%)")
    print(f"Max Drawdown:   {main_mdd:.2f}%")
    print(f"─" * 65)
    print(f"Baseline Sharpe: Plain PCA={plain_sr:.3f}  Momentum={mom_sr:.3f}")
    print(f"─" * 65)

    if main_sr > plain_sr:
        print(f"  ✓ Regularization IMPROVES Sharpe by {main_sr - plain_sr:.3f}")
    else:
        print(f"  ✗ Regularization did not improve Sharpe (gap={main_sr - plain_sr:.3f})")

    best_lam = lambda_comp.loc["Sharpe Ratio"].idxmax()
    best_sr = lambda_comp.loc["Sharpe Ratio"].max()
    print(f"  Best λ in sensitivity: {best_lam} (Sharpe={best_sr:.3f})")
    print("=" * 65)
    print(f"\nAll outputs saved to: {output_dir}/")


if __name__ == "__main__":
    main()
