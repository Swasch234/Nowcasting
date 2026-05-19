"""
evaluator.py — Model evaluation and statistical testing.

Metrics
───────
  RMSE                    Root mean squared error (penalizes large misses)
  MAE                     Mean absolute error (robust to outliers)
  MAPE                    Mean absolute percentage error
  Directional Accuracy    % of months where model called correct sign of growth
  Correlation             Pearson r between forecast and actual

Statistical tests
──────────────────
  Diebold-Mariano (1995) — formally tests whether one model's forecast error
  is significantly smaller than the benchmark (AR).  We use the Harvey,
  Leybourne & Newbold (1997) small-sample correction.  A negative DM statistic
  means the model beats the AR; p < 0.05 means the improvement is significant.

  Note: DM test assumes covariance-stationary forecast errors.  For h-step-ahead
  forecasts (h > 1) the MA(h-1) correction to the variance is applied.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


# ── Point metrics ──────────────────────────────────────────────────────────────

def compute_metrics(results: pd.DataFrame) -> pd.DataFrame:
    """
    Compute RMSE, MAE, MAPE, directional accuracy, and correlation for each model.

    Parameters
    ----------
    results : pd.DataFrame
        Output of ExpandingWindowBacktester.run().

    Returns
    -------
    pd.DataFrame
        One row per model, sorted by RMSE.
    """
    rows = []
    for model_name, grp in results.groupby("model_name"):
        actual   = grp["actual"].values
        forecast = grp["forecast"].values
        errors   = grp["error"].values

        rmse    = np.sqrt(np.mean(errors ** 2))
        mae     = np.mean(np.abs(errors))
        mape    = np.mean(np.abs(errors / np.where(actual == 0, np.nan, actual))) * 100
        dir_acc = grp["direction_correct"].mean() * 100
        corr    = float(np.corrcoef(actual, forecast)[0, 1])

        rows.append({
            "Model":                  model_name,
            "RMSE (pp)":              round(rmse, 3),
            "MAE (pp)":               round(mae, 3),
            "MAPE (%)":               round(mape, 2),
            "Directional Acc. (%)":   round(dir_acc, 1),
            "Correlation":            round(corr, 3),
            "N forecasts":            len(grp),
        })

    df = pd.DataFrame(rows).set_index("Model").sort_values("RMSE (pp)")
    return df


# ── Diebold-Mariano test ───────────────────────────────────────────────────────

def diebold_mariano_test(
    results: pd.DataFrame,
    benchmark_name: str = "AR Baseline",
    h: int = 1,
) -> pd.DataFrame:
    """
    Test whether each model significantly outperforms the AR baseline.

    Uses Harvey, Leybourne & Newbold (1997) small-sample correction.

    Parameters
    ----------
    results        : backtest results DataFrame
    benchmark_name : name of the model to use as benchmark
    h              : forecast horizon in months (1 = nowcast)

    Returns
    -------
    pd.DataFrame
        DM statistic, p-value, and verdict for each non-benchmark model.
    """
    bench = results[results["model_name"] == benchmark_name].set_index("date")
    if bench.empty:
        logger.warning(f"Benchmark '{benchmark_name}' not found in results.")
        return pd.DataFrame()

    bench_errors = bench["error"].values
    rows = []

    for model_name, grp in results.groupby("model_name"):
        if model_name == benchmark_name:
            continue

        grp = grp.set_index("date")
        common = bench.index.intersection(grp.index)
        if len(common) < 10:
            continue

        e1 = bench.loc[common, "error"].values   # benchmark squared errors
        e2 = grp.loc[common, "error"].values     # model squared errors
        T  = len(common)

        # Loss differential: d_t = e1_t^2 - e2_t^2
        # Negative mean(d) → model has larger errors than benchmark (bad)
        # Positive mean(d) → model beats benchmark
        d = e1 ** 2 - e2 ** 2

        # Newey-West variance estimator for MA(h-1) autocorrelation
        gamma_0 = np.var(d, ddof=1)
        gamma_h = 0.0
        for k in range(1, h):
            gamma_h += np.cov(d[k:], d[:-k])[0, 1]
        var_d = (gamma_0 + 2 * gamma_h) / T

        # HLN small-sample correction
        dm_stat = np.mean(d) / np.sqrt(var_d) if var_d > 0 else np.nan
        hln_adj = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
        dm_hln  = dm_stat * hln_adj if not np.isnan(dm_stat) else np.nan

        # Two-sided t-distribution p-value
        p_value = 2 * stats.t.sf(abs(dm_hln), df=T - 1) if not np.isnan(dm_hln) else np.nan

        rows.append({
            "Model":              model_name,
            "vs. Benchmark":      benchmark_name,
            "DM Statistic (HLN)": round(dm_hln, 3) if not np.isnan(dm_hln) else np.nan,
            "p-value":            round(p_value, 4) if not np.isnan(p_value) else np.nan,
            "Beats Benchmark":    bool(dm_hln > 0) if not np.isnan(dm_hln) else False,
            "Significant (5%)":   bool(p_value < 0.05) if not np.isnan(p_value) else False,
            "N":                  T,
        })

    return pd.DataFrame(rows).set_index("Model")


# ── Rolling RMSE ───────────────────────────────────────────────────────────────

def rolling_rmse(results: pd.DataFrame, window: int = 24) -> pd.DataFrame:
    """
    Compute rolling RMSE for each model over a trailing `window`-month window.
    Shows whether model skill is stable or deteriorates over time.
    """
    frames = {}
    for model_name, grp in results.groupby("model_name"):
        s = grp.set_index("date")["abs_error"] ** 2
        s = s.sort_index()
        rolling = s.rolling(window, min_periods=window // 2).mean().apply(np.sqrt)
        frames[model_name] = rolling
    return pd.DataFrame(frames).dropna(how="all")


# ── Feature importance summary ─────────────────────────────────────────────────

def summarize_feature_importance(fi_log: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate LASSO coefficient log into a feature importance table.
    Shows which features were consistently selected and their average effect.
    """
    if fi_log.empty:
        return pd.DataFrame()

    summary = (
        fi_log.groupby("feature")
        .agg(
            times_selected=("coefficient", "count"),
            mean_abs_coef=("abs_coefficient", "mean"),
            mean_coef=("coefficient", "mean"),
        )
        .sort_values("mean_abs_coef", ascending=False)
    )
    summary["selection_rate (%)"] = (
        summary["times_selected"] / fi_log["date"].nunique() * 100
    ).round(1)
    return summary.round(4)
