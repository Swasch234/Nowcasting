"""
nowcaster.py — Nowcasting models for PCE growth.

Models
──────
1. ARBaseline       — AR(p) model (benchmark; uses only lagged PCE)
2. LASSONowcaster   — LASSO regression with time-series cross-validation
3. ElasticNetNowcaster — ElasticNet with time-series cross-validation
4. EnsembleNowcaster   — Equal-weight average of LASSO + ElasticNet

All models share a common interface:
  .fit(X_train, y_train)   — train (or retrain) on supplied data
  .predict(X_test)         — return point forecast(s)
  .selected_features()     — names of features with non-zero coefficient (sparse models)
  .alpha_                  — chosen regularization strength

Time-series cross-validation note
───────────────────────────────────
sklearn's standard CV shuffles observations, which is wrong for time series
(it leaks future data into the training fold).  We use TimeSeriesSplit, which
always trains on the past and validates on the future, matching the expanding-
window logic of the backtester.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, ElasticNetCV, Lasso, LassoCV
from sklearn.model_selection import TimeSeriesSplit

from config import (
    CV_FOLDS,
    ELASTICNET_ALPHAS,
    ELASTICNET_L1_RATIOS,
    LASSO_ALPHAS,
    RANDOM_STATE,
)

logger = logging.getLogger(__name__)


# ── Base class ─────────────────────────────────────────────────────────────────

class BaseNowcaster(ABC):
    """Abstract base class shared by all nowcasting models."""

    def __init__(self, name: str):
        self.name = name
        self._model = None
        self.alpha_: float | None = None

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseNowcaster":
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        ...

    def selected_features(self) -> list[str]:
        """Return feature names with non-zero coefficient (for sparse models)."""
        return []


# ── AR Baseline ────────────────────────────────────────────────────────────────

class ARBaseline(BaseNowcaster):
    """
    AR(p) benchmark.  Uses only the lagged PCE growth columns (pce_yoy_lag1 …).
    If none are present in X, falls back to the training-set mean.
    This is the benchmark every other model must beat to add value.
    """

    def __init__(self):
        super().__init__("AR Baseline")
        self._coefs: pd.Series | None = None
        self._intercept: float = 0.0
        self._ar_cols: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ARBaseline":
        self._ar_cols = [c for c in X.columns if c.startswith("pce_yoy_lag")]
        if not self._ar_cols:
            logger.warning("AR Baseline: no lagged PCE columns found — using mean forecast.")
            self._intercept = float(y.mean())
            return self

        from sklearn.linear_model import LinearRegression
        lr = LinearRegression()
        X_ar = X[self._ar_cols].fillna(y.mean())
        lr.fit(X_ar, y)
        self._coefs     = pd.Series(lr.coef_, index=self._ar_cols)
        self._intercept = lr.intercept_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._ar_cols:
            return np.full(len(X), self._intercept)
        X_ar = X[self._ar_cols].fillna(0)
        return self._intercept + X_ar.values @ self._coefs.values


# ── LASSO Nowcaster ────────────────────────────────────────────────────────────

class LASSONowcaster(BaseNowcaster):
    """
    LASSO regression with automatic hyperparameter selection via
    time-series cross-validation (LassoCV).

    LASSO is appropriate here because:
    • We have many more features than observations (p >> n risk).
    • Economic theory suggests only a subset of high-frequency indicators
      should matter — LASSO enforces this sparsity automatically.
    • The selected features are directly interpretable.
    """

    def __init__(self):
        super().__init__("LASSO")
        self._feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LASSONowcaster":
        tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
        self._model = LassoCV(
            alphas=LASSO_ALPHAS,
            cv=tscv,
            max_iter=10_000,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        self._model.fit(X.values, y.values)
        self.alpha_ = self._model.alpha_
        self._feature_names = list(X.columns)

        n_selected = (self._model.coef_ != 0).sum()
        logger.debug(
            f"LASSO: α={self.alpha_:.4f}, "
            f"{n_selected}/{len(self._feature_names)} features selected"
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict(X.values)

    def selected_features(self) -> list[str]:
        if self._model is None:
            return []
        mask = self._model.coef_ != 0
        coefs = pd.Series(self._model.coef_, index=self._feature_names)
        return coefs[mask].sort_values(key=abs, ascending=False).index.tolist()

    def coef_series(self) -> pd.Series:
        """Return all coefficients as a named Series (zero = excluded by LASSO)."""
        if self._model is None:
            return pd.Series(dtype=float)
        return pd.Series(self._model.coef_, index=self._feature_names)


# ── ElasticNet Nowcaster ───────────────────────────────────────────────────────

class ElasticNetNowcaster(BaseNowcaster):
    """
    ElasticNet (L1 + L2 penalty) with time-series CV.

    ElasticNet is preferred over pure LASSO when:
    • Correlated predictors exist (LASSO arbitrarily drops one; ElasticNet
      tends to keep both with shrunk coefficients).
    • Google Trends keywords within the same group are highly correlated.

    Both α (overall regularization) and l1_ratio (L1 vs L2 balance) are
    selected via joint grid search with TimeSeriesSplit.
    """

    def __init__(self):
        super().__init__("ElasticNet")
        self._feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ElasticNetNowcaster":
        tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
        self._model = ElasticNetCV(
            alphas=ELASTICNET_ALPHAS,
            l1_ratio=ELASTICNET_L1_RATIOS,
            cv=tscv,
            max_iter=10_000,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        self._model.fit(X.values, y.values)
        self.alpha_ = self._model.alpha_
        self._feature_names = list(X.columns)

        n_selected = (self._model.coef_ != 0).sum()
        logger.debug(
            f"ElasticNet: α={self.alpha_:.4f}, "
            f"l1_ratio={self._model.l1_ratio_:.2f}, "
            f"{n_selected}/{len(self._feature_names)} features non-zero"
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict(X.values)

    def selected_features(self) -> list[str]:
        if self._model is None:
            return []
        mask = self._model.coef_ != 0
        coefs = pd.Series(self._model.coef_, index=self._feature_names)
        return coefs[mask].sort_values(key=abs, ascending=False).index.tolist()

    def coef_series(self) -> pd.Series:
        if self._model is None:
            return pd.Series(dtype=float)
        return pd.Series(self._model.coef_, index=self._feature_names)


# ── Ensemble ───────────────────────────────────────────────────────────────────

class EnsembleNowcaster(BaseNowcaster):
    """
    Simple equal-weight average of LASSO and ElasticNet predictions.

    Model averaging is well-established in the forecasting literature as a
    robust way to improve out-of-sample accuracy (Timmermann 2006).  It is
    particularly useful when individual models have complementary strengths:
    LASSO for hard sparsity, ElasticNet for correlated-feature robustness.
    """

    def __init__(self):
        super().__init__("Ensemble (LASSO + ElasticNet)")
        self.lasso = LASSONowcaster()
        self.enet  = ElasticNetNowcaster()

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "EnsembleNowcaster":
        self.lasso.fit(X, y)
        self.enet.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p_lasso = self.lasso.predict(X)
        p_enet  = self.enet.predict(X)
        return (p_lasso + p_enet) / 2.0

    def selected_features(self) -> list[str]:
        """Features selected by both LASSO and ElasticNet (intersection)."""
        lasso_sel = set(self.lasso.selected_features())
        enet_sel  = set(self.enet.selected_features())
        shared    = lasso_sel & enet_sel
        # Return in LASSO order (sorted by |coef|)
        return [f for f in self.lasso.selected_features() if f in shared]


# ── Factory ────────────────────────────────────────────────────────────────────

def all_models() -> dict[str, BaseNowcaster]:
    """Return one fresh instance of each model, keyed by name."""
    return {
        "AR Baseline": ARBaseline(),
        "LASSO":       LASSONowcaster(),
        "ElasticNet":  ElasticNetNowcaster(),
        "Ensemble":    EnsembleNowcaster(),
    }
