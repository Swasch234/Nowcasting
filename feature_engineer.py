"""
feature_engineer.py — Build the feature matrix for the nowcasting models.

Three classes of features
─────────────────────────
1. Target lags      — AR terms: PCE growth at t-1, t-2, t-3
2. FRED features    — YoY / level transforms + rolling statistics (3m, 6m, 12m)
3. Trends features  — YoY change in Google Trends score + rolling z-score

Critical: publication-lag enforcement
──────────────────────────────────────
Every FRED series has a known publication lag.  When we build the feature matrix
for month t, we must only use observations of each series up to
  t - publication_lag_months - 1
to avoid look-ahead bias.  This is enforced row-by-row via _lag_shift().

Calendar features
──────────────────
Monthly dummy variables and a holiday-month indicator (November/December)
capture seasonality without requiring external seasonal-adjustment packages.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import (
    FRED_PREDICTORS,
    MAX_LAGS,
    ROLLING_WINDOWS,
    START_DATE,
    TARGET,
)

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Transform raw series into a model-ready feature matrix.

    Parameters
    ----------
    target   : pd.Series  — PCE in levels (monthly)
    fred_df  : pd.DataFrame — FRED predictors in levels (monthly)
    trends_df: pd.DataFrame — Google Trends scores (monthly), may be empty
    """

    def __init__(
        self,
        target: pd.Series,
        fred_df: pd.DataFrame,
        trends_df: pd.DataFrame,
    ):
        self.target    = target
        self.fred_df   = fred_df
        self.trends_df = trends_df

        self._target_yoy: pd.Series | None = None
        self.feature_matrix: pd.DataFrame | None = None
        self.target_aligned: pd.Series | None = None
        self.feature_names: list[str] = []

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _yoy(s: pd.Series) -> pd.Series:
        """Year-over-year % change."""
        return s.pct_change(12) * 100

    @staticmethod
    def _mom(s: pd.Series) -> pd.Series:
        """Month-over-month % change."""
        return s.pct_change(1) * 100

    @staticmethod
    def _lag_shift(s: pd.Series, lag: int) -> pd.Series:
        """
        Shift a series forward by `lag` months to enforce publication lag.
        lag=1 → the value for month t appears in row t+1, so when we predict
                 month t+1 we can only see up to month t.
        """
        return s.shift(lag)

    @staticmethod
    def _rolling_mean(s: pd.Series, window: int) -> pd.Series:
        return s.rolling(window, min_periods=max(1, window // 2)).mean()

    @staticmethod
    def _rolling_zscore(s: pd.Series, window: int) -> pd.Series:
        mu  = s.rolling(window, min_periods=max(1, window // 2)).mean()
        sig = s.rolling(window, min_periods=max(1, window // 2)).std()
        return (s - mu) / sig.replace(0, np.nan)

    # ── Target transformation ──────────────────────────────────────────────────

    def _build_target_yoy(self) -> pd.Series:
        """Convert PCE levels to year-over-year % growth (the thing we forecast)."""
        yoy = self._yoy(self.target)
        yoy.name = "pce_yoy"
        self._target_yoy = yoy
        return yoy

    # ── AR features ───────────────────────────────────────────────────────────

    def _build_ar_features(self) -> pd.DataFrame:
        """
        Lagged values of the target (AR terms).
        Lag k → we use PCE growth from k months ago (always available).
        """
        if self._target_yoy is None:
            self._build_target_yoy()
        frames = {}
        for k in range(1, MAX_LAGS + 1):
            frames[f"pce_yoy_lag{k}"] = self._target_yoy.shift(k)
        df = pd.DataFrame(frames)
        logger.info(f"  AR features: {df.shape[1]}")
        return df

    # ── FRED features ──────────────────────────────────────────────────────────

    def _build_fred_features(self) -> pd.DataFrame:
        """
        For each FRED predictor:
          a. Apply the series-specific transform (yoy / level).
          b. Shift by publication_lag_months to enforce real-time availability.
          c. Compute rolling means at 3, 6, 12 months.
          d. Compute rolling z-score at 12 months (deviation from trend).
        """
        frames: dict[str, pd.Series] = {}

        for name, meta in FRED_PREDICTORS.items():
            if name not in self.fred_df.columns:
                continue
            raw = self.fred_df[name]

            # Transform
            if meta["transform"] == "yoy":
                series = self._yoy(raw)
            elif meta["transform"] == "mom":
                series = self._mom(raw)
            else:
                series = raw.copy()

            # Publication lag enforcement
            lag = meta["publication_lag_months"]
            shifted = self._lag_shift(series, lag)
            frames[f"{name}_t"] = shifted

            # Rolling features (computed on the lag-shifted series)
            for w in ROLLING_WINDOWS:
                frames[f"{name}_roll{w}m"] = self._rolling_mean(shifted, w)

            # 12-month rolling z-score (deviation from recent trend)
            frames[f"{name}_zscore12m"] = self._rolling_zscore(shifted, 12)

        df = pd.DataFrame(frames)
        logger.info(f"  FRED features: {df.shape[1]}")
        return df

    # ── Google Trends features ─────────────────────────────────────────────────

    def _build_trends_features(self) -> pd.DataFrame:
        """
        For each Trends keyword:
          a. YoY change (searches accelerating = stronger signal).
          b. 3-month rolling mean (smooth noise).
          c. 12-month rolling z-score (deviation from seasonal norms).

        Google Trends is available with no publication lag — it can be used
        contemporaneously for month t.
        """
        if self.trends_df.empty:
            return pd.DataFrame()

        frames: dict[str, pd.Series] = {}

        for col in self.trends_df.columns:
            s = self.trends_df[col]
            frames[f"{col}_yoy"]      = self._yoy(s)
            frames[f"{col}_roll3m"]   = self._rolling_mean(s, 3)
            frames[f"{col}_zscore12m"] = self._rolling_zscore(s, 12)

        df = pd.DataFrame(frames)
        logger.info(f"  Trends features: {df.shape[1]}")
        return df

    # ── Calendar features ──────────────────────────────────────────────────────

    def _build_calendar_features(self, index: pd.DatetimeIndex) -> pd.DataFrame:
        """
        Month-of-year dummies (drop January to avoid multicollinearity) and a
        holiday-season indicator for November–December (elevated retail spending).
        """
        months = pd.get_dummies(
            pd.Series(index.month, index=index, name="month"),
            prefix="month",
            drop_first=True,      # drop month_1 (January) as baseline
        ).astype(float)

        holiday = (index.month.isin([11, 12])).astype(float)
        months["holiday_season"] = holiday

        logger.info(f"  Calendar features: {months.shape[1]}")
        return months

    # ── Master build ───────────────────────────────────────────────────────────

    def build(self) -> tuple[pd.DataFrame, pd.Series]:
        """
        Assemble the full feature matrix and aligned target series.

        Returns
        -------
        X : pd.DataFrame   — Feature matrix (rows = months, columns = features)
        y : pd.Series      — PCE YoY growth (aligned to X)
        """
        logger.info("Building feature matrix...")

        target_yoy = self._build_target_yoy()

        blocks = [
            self._build_ar_features(),
            self._build_fred_features(),
            self._build_trends_features(),
        ]

        X = pd.concat(blocks, axis=1)
        X = pd.concat([
            X,
            self._build_calendar_features(X.index),
        ], axis=1)

        # Align target and features on the same date index
        common = X.index.intersection(target_yoy.index)
        X = X.loc[common]
        y = target_yoy.loc[common]

        # Restrict to estimation start date
        mask = X.index >= START_DATE
        X, y = X[mask], y[mask]

        # Drop columns that are >40% missing
        missing_share = X.isnull().mean()
        dropped = missing_share[missing_share > 0.4].index.tolist()
        if dropped:
            logger.info(f"  Dropping {len(dropped)} features (>40% missing): {dropped[:5]}…")
        X = X.drop(columns=dropped)

        # Drop rows where target is missing
        valid = y.notna()
        X, y = X[valid], y[valid]

        self.feature_matrix  = X
        self.target_aligned  = y
        self.feature_names   = list(X.columns)

        logger.info(
            f"Feature matrix: {X.shape[0]} months × {X.shape[1]} features  "
            f"({X.index[0].date()} → {X.index[-1].date()})"
        )
        return X, y

    # ── Point-in-time slice (used by backtester) ───────────────────────────────

    def slice_up_to(
        self, forecast_date: pd.Timestamp
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Return the feature matrix and target restricted to data available
        strictly before forecast_date.  Used to simulate real-time forecasting.
        """
        if self.feature_matrix is None:
            self.build()
        mask = self.feature_matrix.index < forecast_date
        return self.feature_matrix[mask], self.target_aligned[mask]


# ── Imputer + Scaler (refit on each expanding window) ─────────────────────────

def impute_and_scale(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    1. Fill remaining NaNs with column medians (fit on train, apply to test).
    2. Standardize (fit on train, apply to test).
    3. Drop any columns that are still fully NaN after imputation.

    Returns: X_train_scaled, X_test_scaled, kept_column_names
    """
    # Drop columns fully missing in training set
    valid_cols = X_train.columns[X_train.notna().any()].tolist()
    X_train = X_train[valid_cols]
    X_test  = X_test[valid_cols]

    # Median imputation (fit on train)
    medians = X_train.median()
    X_train = X_train.fillna(medians)
    X_test  = X_test.fillna(medians)

    # Standard scaling (fit on train)
    scaler = StandardScaler()
    X_train_sc = pd.DataFrame(
        scaler.fit_transform(X_train),
        index=X_train.index,
        columns=valid_cols,
    )
    X_test_sc = pd.DataFrame(
        scaler.transform(X_test),
        index=X_test.index,
        columns=valid_cols,
    )

    return X_train_sc, X_test_sc, valid_cols
