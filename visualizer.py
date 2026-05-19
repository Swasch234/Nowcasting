"""
visualizer.py — Publication-quality charts for the Nowcasting project.

Charts produced
───────────────
  01_nowcast_vs_actual.png       — All model forecasts vs. realised PCE growth
  02_forecast_errors.png         — Error distributions per model (box plot)
  03_rolling_rmse.png            — 24-month rolling RMSE (stability check)
  04_feature_importance.png      — Top LASSO-selected features by |coefficient|
  05_model_comparison.png        — RMSE / Directional Accuracy bar comparison
  06_trends_heatmap.png          — Google Trends keyword correlations with PCE
"""
from __future__ import annotations


import os

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from config import FIG_DPI, OUTPUT_DIR

os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE = {
    "AR Baseline": "#95a5a6",
    "LASSO":       "#2980b9",
    "ElasticNet":  "#e67e22",
    "Ensemble":    "#27ae60",
    "Actual":      "#2c3e50",
}
RECESSION_COLOR = "#d5d5d5"

plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.dpi":         FIG_DPI,
})


def _save(fig: plt.Figure, filename: str) -> None:
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    print(f"  ✓ Saved → {path}")


def _shade_recessions(ax: plt.Axes, recession: Optional[pd.Series]) -> None:
    if recession is None:
        return
    in_rec, start = False, None
    for date, val in recession.items():
        if val == 1 and not in_rec:
            in_rec, start = True, date
        elif val == 0 and in_rec:
            ax.axvspan(start, date, color=RECESSION_COLOR, alpha=0.5, zorder=0)
            in_rec = False
    if in_rec and start is not None:
        ax.axvspan(start, recession.index[-1], color=RECESSION_COLOR, alpha=0.5, zorder=0)


# ── Chart 1: Nowcast vs Actual ─────────────────────────────────────────────────

def plot_nowcast_vs_actual(
    wide: pd.DataFrame,
    recession: pd.Series | None = None,
    save: bool = True,
) -> plt.Figure:
    """
    Line chart overlaying actual PCE YoY growth with all model forecasts.
    Model forecasts are plotted with slight transparency to avoid clutter.
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.suptitle(
        "Nowcasting PCE Growth: Model Forecasts vs. Actual (Pseudo Out-of-Sample)\n"
        "Expanding-window backtest — each forecast uses only past data",
        fontsize=12, fontweight="bold",
    )
    _shade_recessions(ax, recession)

    for col in wide.columns:
        if col == "Actual PCE YoY":
            ax.plot(wide.index, wide[col], color=PALETTE["Actual"],
                    linewidth=2.2, label=col, zorder=5)
        else:
            color = PALETTE.get(col, "#7f8c8d")
            ax.plot(wide.index, wide[col], color=color,
                    linewidth=1.1, alpha=0.8, linestyle="--", label=col)

    ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
    ax.set_ylabel("PCE YoY Growth (%)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.25)

    if recession is not None:
        import matplotlib.patches as mpatches
        rec_patch = mpatches.Patch(color=RECESSION_COLOR, alpha=0.5, label="NBER Recession")
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles + [rec_patch], labels + ["NBER Recession"],
                  fontsize=8, loc="upper left", ncol=2)

    plt.tight_layout()
    if save:
        _save(fig, "01_nowcast_vs_actual.png")
    return fig


# ── Chart 2: Error Distributions ──────────────────────────────────────────────

def plot_error_distributions(results: pd.DataFrame, save: bool = True) -> plt.Figure:
    """
    Box plot of forecast errors by model.
    Ideal: tight box centered near zero.  Wide box = inconsistent model.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(
        "Forecast Error Distribution by Model\n"
        "Error = Forecast − Actual  |  Ideal: tight box centered at 0",
        fontsize=12, fontweight="bold",
    )

    model_order = ["AR Baseline", "LASSO", "ElasticNet", "Ensemble"]
    model_order = [m for m in model_order if m in results["model_name"].unique()]

    data   = [results[results["model_name"] == m]["error"].values for m in model_order]
    colors = [PALETTE.get(m, "#7f8c8d") for m in model_order]

    bp = ax.boxplot(
        data,
        labels=model_order,
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 1.5},
        whiskerprops={"linewidth": 1},
        capprops={"linewidth": 1},
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.axhline(0, color="red", linewidth=0.8, linestyle="--", alpha=0.7, label="Zero error")
    ax.set_ylabel("Forecast Error (percentage points)", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    if save:
        _save(fig, "02_forecast_errors.png")
    return fig


# ── Chart 3: Rolling RMSE ─────────────────────────────────────────────────────

def plot_rolling_rmse(rolling_rmse: pd.DataFrame, save: bool = True) -> plt.Figure:
    """
    24-month rolling RMSE for each model.
    A declining trend = model improving over time (learns new regimes).
    Crossover points show when models gain/lose relative advantage.
    """
    fig, ax = plt.subplots(figsize=(13, 5))
    fig.suptitle(
        "Rolling 24-Month RMSE (Expanding-Window Backtest)\n"
        "Lower = better  |  Stable lines = robust model",
        fontsize=12, fontweight="bold",
    )

    for col in rolling_rmse.columns:
        color = PALETTE.get(col, "#7f8c8d")
        lw    = 2.0 if col == "Ensemble" else 1.2
        ls    = "-" if col == "Ensemble" else "--"
        ax.plot(rolling_rmse.index, rolling_rmse[col], color=color,
                linewidth=lw, linestyle=ls, label=col)

    ax.set_ylabel("RMSE (percentage points)", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    if save:
        _save(fig, "03_rolling_rmse.png")
    return fig


# ── Chart 4: Feature Importance ───────────────────────────────────────────────

def plot_feature_importance(
    fi_summary: pd.DataFrame,
    top_n: int = 20,
    save: bool = True,
) -> plt.Figure:
    """
    Horizontal bar chart of top LASSO-selected features by mean |coefficient|.
    Color encodes sign: red = raises PCE forecast, blue = lowers it.
    """
    if fi_summary.empty:
        logger.warning("Feature importance log is empty — skipping chart.")  # type: ignore[name-defined]
        return plt.figure()

    top = fi_summary.head(top_n).copy()
    labels = top.index.str.replace("_", " ").str.title()
    vals   = top["mean_abs_coef"]
    signs  = top["mean_coef"]
    colors = ["#e74c3c" if s > 0 else "#2980b9" for s in signs]

    fig, ax = plt.subplots(figsize=(11, max(5, top_n * 0.38)))
    fig.suptitle(
        f"Top {top_n} LASSO Features — Mean |Coefficient| (Recent Forecasting Window)\n"
        "Red = raises PCE forecast  |  Blue = lowers PCE forecast",
        fontsize=12, fontweight="bold",
    )
    ax.barh(labels[::-1], vals[::-1], color=colors[::-1], edgecolor="white")
    ax.set_xlabel("Mean |Coefficient|", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    if save:
        _save(fig, "04_feature_importance.png")
    return fig


# ── Chart 5: Model Comparison ─────────────────────────────────────────────────

def plot_model_comparison(metrics: pd.DataFrame, save: bool = True) -> plt.Figure:
    """
    Side-by-side bar charts comparing RMSE and Directional Accuracy across models.
    """
    if metrics.empty:
        return plt.figure()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Model Performance Comparison (Pseudo Out-of-Sample)", fontsize=12, fontweight="bold")

    models = metrics.index.tolist()
    colors = [PALETTE.get(m, "#7f8c8d") for m in models]
    x      = np.arange(len(models))

    # RMSE (lower = better)
    ax1.bar(x, metrics["RMSE (pp)"], color=colors, edgecolor="white", width=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15, ha="right", fontsize=8)
    ax1.set_ylabel("RMSE (percentage points)", fontsize=9)
    ax1.set_title("Root Mean Squared Error  ↓ lower is better", fontsize=9)
    ax1.grid(axis="y", alpha=0.25)

    # Directional accuracy (higher = better)
    ax2.bar(x, metrics["Directional Acc. (%)"], color=colors, edgecolor="white", width=0.6)
    ax2.axhline(50, color="red", linewidth=0.8, linestyle="--", alpha=0.6, label="Random (50%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=15, ha="right", fontsize=8)
    ax2.set_ylabel("Directional Accuracy (%)", fontsize=9)
    ax2.set_title("Directional Accuracy  ↑ higher is better", fontsize=9)
    ax2.set_ylim(0, 105)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    if save:
        _save(fig, "05_model_comparison.png")
    return fig


# ── Chart 6: Google Trends Correlation Heatmap ────────────────────────────────

def plot_trends_correlation_heatmap(
    trends_df: pd.DataFrame,
    target_yoy: pd.Series,
    save: bool = True,
) -> plt.Figure:
    """
    Heatmap showing correlation of each Google Trends keyword with PCE growth
    at lags 0, 1, 2, 3 months.  Negative = stress keyword (searches fall as
    spending rises); positive = activity keyword (searches rise with spending).
    """
    if trends_df.empty:
        print("  [!] Trends data empty — skipping heatmap.")
        return plt.figure()

    common = trends_df.index.intersection(target_yoy.index)
    trends = trends_df.loc[common]
    target = target_yoy.loc[common]

    lags = [0, 1, 2, 3]
    keywords = [c.replace("gtrends_", "").replace("_", " ") for c in trends.columns]
    corr_matrix = np.zeros((len(trends.columns), len(lags)))

    for j, lag in enumerate(lags):
        shifted_target = target.shift(-lag)    # shift target forward → keyword leads
        for i, col in enumerate(trends.columns):
            s = trends[col]
            aligned = pd.concat([s, shifted_target], axis=1).dropna()
            if len(aligned) > 20:
                corr_matrix[i, j] = float(np.corrcoef(aligned.iloc[:, 0], aligned.iloc[:, 1])[0, 1])

    fig, ax = plt.subplots(figsize=(8, max(5, len(keywords) * 0.45)))
    fig.suptitle(
        "Google Trends vs. PCE Growth — Cross-Correlation Heatmap\n"
        "Lag k: keyword at t vs. PCE at t+k  |  Blue=negative, Red=positive",
        fontsize=11, fontweight="bold",
    )

    im = ax.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(lags)))
    ax.set_xticklabels([f"Lag {k}" for k in lags], fontsize=8)
    ax.set_yticks(range(len(keywords)))
    ax.set_yticklabels(keywords, fontsize=8)

    # Annotate cells with correlation values
    for i in range(len(keywords)):
        for j in range(len(lags)):
            val = corr_matrix[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(val) > 0.4 else "black")

    plt.colorbar(im, ax=ax, label="Pearson r", fraction=0.03, pad=0.02)
    plt.tight_layout()
    if save:
        _save(fig, "06_trends_heatmap.png")
    return fig


import logging
logger = logging.getLogger(__name__)
