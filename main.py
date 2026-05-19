"""
main.py — Consumer Spending Nowcasting Pipeline
================================================
Author : Shan Xue
Contact: shan.xue@cgu.edu

Nowcasts monthly PCE growth using high-frequency FRED data and Google Trends.
Demonstrates end-to-end pipeline thinking: raw data → features → model →
rigorous pseudo-OOS backtest → evaluation and visualization.

Pipeline stages
───────────────
  1. Fetch data  (FRED API + Google Trends)
  2. Engineer features  (transforms, lags, rolling stats, publication lags)
  3. Run expanding-window backtest  (AR, LASSO, ElasticNet, Ensemble)
  4. Evaluate  (RMSE, MAE, directional accuracy, Diebold-Mariano test)
  5. Visualize  (6 publication-quality charts)

Quick start
───────────
  pip install -r requirements.txt
  export FRED_API_KEY="your_key_here"
  python main.py                          # full pipeline with Google Trends
  python main.py --no-trends              # skip Trends (faster, no API limits)
"""
from typing import Optional

import argparse
import logging
import os

import pandas as pd

import evaluator as ev
import visualizer as viz
from backtester import ExpandingWindowBacktester
from config import OUTPUT_DIR
from data_fetcher import DataLoader
from feature_engineer import FeatureEngineer

os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DIV = "─" * 64


def section(title: str) -> None:
    print(f"\n{DIV}\n  {title}\n{DIV}")


def main(use_trends: bool = True) -> None:

    print("\n" + "=" * 64)
    print("   Consumer Spending Nowcasting Pipeline")
    print("=" * 64)

    # ── 1. Data Ingestion ──────────────────────────────────────────────────────
    section("1 / 5  Fetching data")

    loader = DataLoader(use_trends=use_trends)
    target, fred_df, trends_df = loader.load()

    target.to_csv(f"{OUTPUT_DIR}/raw_target.csv")
    fred_df.to_csv(f"{OUTPUT_DIR}/raw_fred.csv")
    if not trends_df.empty:
        trends_df.to_csv(f"{OUTPUT_DIR}/raw_trends.csv")

    print(f"\n  ✓ Target (PCE):   {target.index[0].date()} → {target.index[-1].date()}")
    print(f"  ✓ FRED series:    {fred_df.shape[1]} predictors")
    if not trends_df.empty:
        print(f"  ✓ Google Trends:  {trends_df.shape[1]} keywords")
    else:
        print("  ✓ Google Trends:  skipped")

    # ── 2. Feature Engineering ─────────────────────────────────────────────────
    section("2 / 5  Engineering features")

    engineer = FeatureEngineer(target, fred_df, trends_df)
    X, y = engineer.build()

    X.to_csv(f"{OUTPUT_DIR}/feature_matrix.csv")
    y.to_csv(f"{OUTPUT_DIR}/target_yoy.csv")

    print(f"\n  ✓ Feature matrix: {X.shape[0]} months × {X.shape[1]} features")
    print(f"  ✓ Target range:   [{y.min():.2f}%, {y.max():.2f}%]")
    print(f"\n  Feature groups:")
    for prefix, label in [
        ("pce_yoy_lag",  "AR lags"),
        ("gtrends_",     "Google Trends"),
        ("month_",       "Calendar dummies"),
    ]:
        count = sum(1 for c in X.columns if c.startswith(prefix))
        print(f"    {label:<20}: {count} features")
    other = sum(1 for c in X.columns
                if not any(c.startswith(p)
                           for p in ("pce_yoy_lag", "gtrends_", "month_")))
    print(f"    {'FRED-derived':<20}: {other} features")

    # ── 3. Backtest ────────────────────────────────────────────────────────────
    section("3 / 5  Running expanding-window backtest")

    backtester = ExpandingWindowBacktester(X, y)
    results    = backtester.run()
    fi_log     = backtester.feature_importance_log()
    wide       = ExpandingWindowBacktester.pivot_forecasts(results)

    results.to_csv(f"{OUTPUT_DIR}/backtest_results.csv", index=False)
    wide.to_csv(f"{OUTPUT_DIR}/forecasts_wide.csv")
    fi_log.to_csv(f"{OUTPUT_DIR}/feature_importance_log.csv", index=False)

    print(f"\n  ✓ {len(results)} forecast records  "
          f"({results['date'].min().date()} → {results['date'].max().date()})")
    print(f"  ✓ Models evaluated: {sorted(results['model_name'].unique())}")

    # ── 4. Evaluation ──────────────────────────────────────────────────────────
    section("4 / 5  Evaluating model performance")

    metrics = ev.compute_metrics(results)
    dm_tests = ev.diebold_mariano_test(results)
    rolling  = ev.rolling_rmse(results)
    fi_summary = ev.summarize_feature_importance(fi_log)

    metrics.to_csv(f"{OUTPUT_DIR}/model_metrics.csv")
    dm_tests.to_csv(f"{OUTPUT_DIR}/diebold_mariano.csv")
    rolling.to_csv(f"{OUTPUT_DIR}/rolling_rmse.csv")
    fi_summary.to_csv(f"{OUTPUT_DIR}/feature_importance_summary.csv")

    print("\n  Model Performance Metrics (sorted by RMSE):\n")
    print(metrics.to_string())

    print("\n  Diebold-Mariano Tests vs. AR Baseline:\n")
    if not dm_tests.empty:
        print(dm_tests.to_string())
    else:
        print("  (not enough data for DM test)")

    if not fi_summary.empty:
        print(f"\n  Top 10 LASSO Features (by mean |coefficient|):\n")
        print(fi_summary.head(10).to_string())

    # ── 5. Visualizations ─────────────────────────────────────────────────────
    section("5 / 5  Generating charts")

    # Try to load NBER recession data for shading
    try:
        from fredapi import Fred
        from config import FRED_API_KEY
        fred_raw = Fred(api_key=FRED_API_KEY)
        recession = fred_raw.get_series("USREC").resample("ME").last()
    except Exception:
        recession = None

    viz.plot_nowcast_vs_actual(wide, recession=recession)
    viz.plot_error_distributions(results)
    viz.plot_rolling_rmse(rolling)
    viz.plot_feature_importance(fi_summary)
    viz.plot_model_comparison(metrics)
    viz.plot_trends_correlation_heatmap(trends_df, y)

    # ── Summary ────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 64}")
    print("  ✅  Pipeline complete.  All outputs → /output/")
    print(f"{'=' * 64}")

    best_model = metrics.index[0]
    best_rmse  = metrics.loc[best_model, "RMSE (pp)"]
    ar_rmse    = metrics.loc["AR Baseline", "RMSE (pp)"] if "AR Baseline" in metrics.index else None
    rmse_reduction = ((ar_rmse - best_rmse) / ar_rmse * 100) if ar_rmse else None

    print(f"""
      Key Results
      ───────────
      Best model:   {best_model}
      Best RMSE:    {best_rmse:.3f} percentage points
      AR Baseline:  {f'{ar_rmse:.3f}' if ar_rmse else 'N/A'} percentage points
      RMSE reduction vs AR: {f'{rmse_reduction:.1f}%' if rmse_reduction else 'N/A'}

      CSV outputs
  ───────────
  raw_target.csv                  PCE levels (monthly)
  raw_fred.csv                    FRED predictor series (monthly)
  raw_trends.csv                  Google Trends scores (monthly, stitched)
  feature_matrix.csv              Full engineered feature matrix
  target_yoy.csv                  PCE YoY growth (target)
  backtest_results.csv            All forecast records (date, model, actual, forecast)
  forecasts_wide.csv              Forecasts pivoted wide (one column per model)
  feature_importance_log.csv      LASSO coefficients per forecast date
  model_metrics.csv               RMSE, MAE, directional accuracy per model
  diebold_mariano.csv             DM test results vs AR baseline
  rolling_rmse.csv                24-month rolling RMSE per model
  feature_importance_summary.csv  Aggregated LASSO feature importance

  Charts (output/)
  ────────────────
  01_nowcast_vs_actual.png
  02_forecast_errors.png
  03_rolling_rmse.png
  04_feature_importance.png
  05_model_comparison.png
  06_trends_heatmap.png
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consumer Spending Nowcasting Pipeline")
    parser.add_argument(
        "--no-trends",
        action="store_true",
        help="Skip Google Trends fetching (faster; useful when hitting API rate limits)",
    )
    args = parser.parse_args()
    main(use_trends=not args.no_trends)
