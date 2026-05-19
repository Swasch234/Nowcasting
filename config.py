"""
config.py — Central configuration for the Consumer Spending Nowcasting pipeline.

Design principle: every data source carries a 'publication_lag_months' field
so the backtester can correctly simulate real-time availability.  This is the
single most common failure mode in nowcasting research — using data that
would not have been available at the time of the forecast.

FRED API key: https://fred.stlouisfed.org/docs/api/api_key.html  (free)
"""
from __future__ import annotations

import os

FRED_API_KEY = os.environ.get("FRED_API_KEY", "5a425e0b9a778c93a257c410bb51cf83")

# ── Target Variable ────────────────────────────────────────────────────────────
TARGET = {
    "id":                  "PCE",
    "name":                "pce",
    "description":         "Personal Consumption Expenditures (Billions, monthly)",
    "publication_lag_months": 1,      # released ~4 weeks after the reference month
    "transform":           "yoy",     # year-over-year % change
}

# ── FRED High-Frequency Predictors ────────────────────────────────────────────
# publication_lag_months: how many months after the reference period the data
# is released.  0 = same month (weekly data available in real time).

FRED_PREDICTORS = {
    # ── Weekly (lag = 0: available during the reference month) ──
    "initial_claims": {
        "id": "ICSA",
        "description": "Initial Jobless Claims (thousands, weekly)",
        "frequency": "W",
        "publication_lag_months": 0,
        "transform": "yoy",
        "theme": "labor",
    },
    "continued_claims": {
        "id": "CCSA",
        "description": "Continued Claims (Insured Unemployment, thousands, weekly)",
        "frequency": "W",
        "publication_lag_months": 0,
        "transform": "yoy",
        "theme": "labor",
    },
    "gasoline_price": {
        "id": "GASREGCOVW",
        "description": "US Regular Conventional Gas Price ($/gallon, weekly)",
        "frequency": "W",
        "publication_lag_months": 0,
        "transform": "yoy",
        "theme": "costs",
    },
    "mortgage_rate": {
        "id": "MORTGAGE30US",
        "description": "30-Year Fixed Rate Mortgage Average (%)",
        "frequency": "W",
        "publication_lag_months": 0,
        "transform": "level",
        "theme": "credit",
    },
    # ── Monthly (lag = 0-1 months) ──────────────────────────────
    "consumer_sentiment": {
        "id": "UMCSENT",
        "description": "University of Michigan Consumer Sentiment",
        "frequency": "M",
        "publication_lag_months": 0,
        "transform": "yoy",
        "theme": "sentiment",
    },
    "retail_sales_ex_auto": {
        "id": "RSXFS",
        "description": "Advance Retail Sales: Retail & Food Services excl. Auto (Millions)",
        "frequency": "M",
        "publication_lag_months": 0,        # advance release ~2 weeks after month end
        "transform": "yoy",
        "theme": "spending",
    },
    "revolving_credit": {
        "id": "REVOLSL",
        "description": "Revolving Consumer Credit Outstanding (Millions)",
        "frequency": "M",
        "publication_lag_months": 1,
        "transform": "yoy",
        "theme": "credit",
    },
    "personal_income": {
        "id": "PI",
        "description": "Personal Income (Billions, monthly)",
        "frequency": "M",
        "publication_lag_months": 1,
        "transform": "yoy",
        "theme": "income",
    },
    "unemployment_rate": {
        "id": "UNRATE",
        "description": "Unemployment Rate (%, monthly)",
        "frequency": "M",
        "publication_lag_months": 0,
        "transform": "level",
        "theme": "labor",
    },
    "industrial_production": {
        "id": "INDPRO",
        "description": "Industrial Production Index",
        "frequency": "M",
        "publication_lag_months": 1,
        "transform": "yoy",
        "theme": "production",
    },
    "housing_starts": {
        "id": "HOUST",
        "description": "Housing Starts (thousands, monthly)",
        "frequency": "M",
        "publication_lag_months": 1,
        "transform": "yoy",
        "theme": "housing",
    },
}

# ── Google Trends Keywords ─────────────────────────────────────────────────────
# Grouped by consumer-spending theme.  The pipeline fetches each group together
# so that Google normalizes scores within-group (comparable across time via the
# overlapping-window stitching method implemented in data_fetcher.py).

GOOGLE_TRENDS_KEYWORDS = {
    "online_shopping": [
        "amazon shopping",
        "online shopping",
        "buy online",
    ],
    "restaurant_dining": [
        "restaurant near me",
        "food delivery",
        "doordash",
    ],
    "financial_stress": [
        "credit card debt",
        "buy now pay later",
        "payday loan",
    ],
    "travel_leisure": [
        "flights",
        "hotel deals",
        "vacation",
    ],
    "labor_market": [
        "unemployment benefits",
        "job search",
        "indeed jobs",
    ],
    "big_ticket": [
        "car dealership",
        "appliance sale",
        "furniture store",
    ],
}

GOOGLE_TRENDS_GEO       = "US"
GOOGLE_TRENDS_TIMEFRAME = "2004-01-01 2025-12-31"

# ── Pipeline Settings ──────────────────────────────────────────────────────────
START_DATE      = "2006-01-01"    # start of estimation sample
END_DATE        = None            # None → latest available
MIN_TRAIN_YEARS = 5               # minimum years in expanding window before predicting
MAX_LAGS        = 3               # lags of target to include as autoregressive features
ROLLING_WINDOWS = [3, 6, 12]     # months for rolling mean / std features

# ── Model Hyperparameters ──────────────────────────────────────────────────────
LASSO_ALPHAS       = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
ELASTICNET_ALPHAS  = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5]
ELASTICNET_L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9]
CV_FOLDS           = 5            # TimeSeriesSplit folds for hyperparameter tuning
RANDOM_STATE       = 42

# ── Output ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR = "output"
FIG_DPI    = 150
