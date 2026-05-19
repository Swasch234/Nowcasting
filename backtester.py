"""
backtester.py — Expanding-window pseudo out-of-sample backtesting.

This is the methodological heart of the project and the hardest part to get right.

What we do
──────────
For each forecast month t in the evaluation window:
  1. Build the training set from all months BEFORE t.
  2. Impute missing values and standardize (fit on train only).
  3. Fit each model on the training set.
  4. Build a one-row 'test' feature vector for month t using only data
     that was publication-lag-available at the time the forecast is made.
  5. Predict PCE growth for month t.
  6. Record the prediction, actual, and model metadata.

What we explicitly avoid
──────────────────────────
  • Random CV (would shuffle time): we use expanding windows only.
  • Full-sample normalization (would leak mean/variance of future data):
    StandardScaler is fit exclusively on the training fold.
  • Using data with lag L for month t when the actual release date is t + L:
    the publication_lag_months field in config.py is enforced in
    feature_engineer.py via column-level shifts.

The result is a genuine pseudo-OOS forecast record that fairly represents
what the model would have predicted in real time.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from config import MIN_TRAIN_YEARS
from feature_engineer import impute_and_scale
from nowcaster import BaseNowcaster, all_models

logger = logging.getLogger(__name__)


# ── Result container ───────────────────────────────────────────────────────────

@dataclass
class ForecastRecord:
    """One row in the backtest results table."""
    date:       pd.Timestamp
    actual:     float
    model_name: str
    forecast:   float
    error:      float = field(init=False)
    abs_error:  float = field(init=False)
    direction_correct: bool = field(init=False)

    def __post_init__(self):
        self.error             = self.forecast - self.actual
        self.abs_error         = abs(self.error)
        self.direction_correct = (self.forecast >= 0) == (self.actual >= 0)


# ── Backtester ─────────────────────────────────────────────────────────────────

class ExpandingWindowBacktester:
    """
    Run a full expanding-window backtest for all nowcasting models.

    Parameters
    ----------
    X : pd.DataFrame    Full feature matrix (all months).
    y : pd.Series       PCE YoY growth (all months, aligned to X).
    min_train_years : int
        Minimum number of years of training data before we start forecasting.
        Default from config.py.  Ensures the first forecast has a reasonable
        amount of history for LASSO's time-series cross-validation.
    """

    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        min_train_years: int = MIN_TRAIN_YEARS,
    ):
        self.X = X
        self.y = y
        self.min_train_months = min_train_years * 12
        self._records: list[ForecastRecord] = []
        self._feature_importance_log: list[dict] = []

    # ── Core backtest loop ────────────────────────────────────────────────────

    def run(self) -> pd.DataFrame:
        """
        Execute the expanding-window backtest.

        Returns
        -------
        pd.DataFrame
            One row per (date, model) with columns:
            date, model_name, actual, forecast, error, abs_error,
            direction_correct.
        """
        dates = self.y.index
        n = len(dates)

        if n <= self.min_train_months:
            raise ValueError(
                f"Sample too small ({n} months) for min_train_years={self.min_train_months // 12}. "
                f"Reduce MIN_TRAIN_YEARS in config.py or use an earlier START_DATE."
            )

        eval_dates = dates[self.min_train_months:]
        logger.info(
            f"Backtest: {len(eval_dates)} forecast dates  "
            f"({eval_dates[0].date()} → {eval_dates[-1].date()})"
        )

        for i, forecast_date in enumerate(eval_dates):
            if i % 12 == 0:
                logger.info(f"  Forecasting: {forecast_date.date()}  "
                            f"(train={self.min_train_months + i} months)")

            # Build train / test split
            train_mask = self.X.index < forecast_date
            X_train    = self.X[train_mask]
            y_train    = self.y[train_mask]

            if forecast_date not in self.X.index:
                continue
            X_test_raw = self.X.loc[[forecast_date]]

            # Skip if actual is missing (e.g. latest incomplete month)
            if pd.isna(self.y[forecast_date]):
                continue

            actual = float(self.y[forecast_date])

            # Impute + scale (fit ONLY on train)
            X_train_sc, X_test_sc, kept_cols = impute_and_scale(
                X_train, X_test_raw
            )
            y_train_clean = y_train.loc[X_train_sc.index]

            # Drop rows where target is NaN in training set
            valid = y_train_clean.notna()
            X_train_sc = X_train_sc[valid]
            y_train_clean = y_train_clean[valid]

            if len(X_train_sc) < 24:
                continue   # skip if insufficient clean training data

            # Fit and predict all models
            models = all_models()
            for model_name, model in models.items():
                try:
                    model.fit(X_train_sc, y_train_clean)
                    pred = float(model.predict(X_test_sc)[0])
                except Exception as exc:
                    logger.warning(f"  {model_name} failed at {forecast_date.date()}: {exc}")
                    continue

                self._records.append(
                    ForecastRecord(
                        date=forecast_date,
                        actual=actual,
                        model_name=model_name,
                        forecast=pred,
                    )
                )

                # Log feature importance for LASSO (last 12 months only — avoid bloat)
                if model_name == "LASSO" and i >= len(eval_dates) - 12:
                    self._log_feature_importance(model, forecast_date, kept_cols)

        logger.info(f"Backtest complete: {len(self._records)} forecast records.")
        return self._to_dataframe()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _log_feature_importance(
        self,
        model: BaseNowcaster,
        date: pd.Timestamp,
        kept_cols: list[str],
    ) -> None:
        """Record LASSO coefficient magnitudes for the most recent forecasts."""
        if not hasattr(model, "coef_series"):
            return
        coefs = model.coef_series()  # type: ignore[attr-defined]
        for feat, coef in coefs.items():
            if coef != 0:
                self._feature_importance_log.append({
                    "date": date,
                    "feature": feat,
                    "coefficient": coef,
                    "abs_coefficient": abs(coef),
                })

    def _to_dataframe(self) -> pd.DataFrame:
        rows = [
            {
                "date":             r.date,
                "model_name":       r.model_name,
                "actual":           r.actual,
                "forecast":         r.forecast,
                "error":            r.error,
                "abs_error":        r.abs_error,
                "direction_correct":r.direction_correct,
            }
            for r in self._records
        ]
        return pd.DataFrame(rows)

    def feature_importance_log(self) -> pd.DataFrame:
        """LASSO coefficient log for the most recent forecasting window."""
        return pd.DataFrame(self._feature_importance_log)

    # ── Convenience: pivot wide ───────────────────────────────────────────────

    @staticmethod
    def pivot_forecasts(results: pd.DataFrame) -> pd.DataFrame:
        """
        Pivot backtest results so each model's forecast is one column.
        Useful for plotting all forecasts on the same axes.
        """
        actual = results.drop_duplicates("date").set_index("date")["actual"]
        wide = results.pivot(index="date", columns="model_name", values="forecast")
        wide.insert(0, "Actual PCE YoY", actual)
        return wide
