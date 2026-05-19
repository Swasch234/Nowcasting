# Consumer Spending Nowcasting Pipeline

A Python pipeline that nowcasts monthly PCE (Personal Consumption Expenditures) growth
using a high-frequency feature set drawn from FRED and Google Trends.  LASSO and
ElasticNet automatically select the most informative signals; a rigorous expanding-window
backtest produces honest pseudo-out-of-sample forecast records.

The project demonstrates the core skills required at firms like Plaid: building a data
pipeline from raw, heterogeneous sources; handling publication lags correctly; extracting
signal from noise; and evaluating models with proper time-series methodology.

---

## Key Methodology Points

| Decision | Implementation | Why It Matters |
|---|---|---|
| **Publication-lag enforcement** | Each FRED series shifted by `publication_lag_months` | Prevents look-ahead bias |
| **Expanding (not rolling) window** | Train set grows monotonically | Matches real-time forecasting |
| **Time-series CV** | `TimeSeriesSplit` for LASSO/ElasticNet tuning | Prevents data leakage in model selection |
| **Fit-on-train normalization** | `StandardScaler` fitted exclusively on training fold | Prevents variance leakage from future data |
| **Google Trends stitching** | Overlapping 6-month windows rescaled at overlap | Produces temporally consistent long-run series |
| **Diebold-Mariano test** | HLN small-sample corrected | Formally tests whether improvement over AR is significant |

---

## Models

| Model | Description |
|---|---|
| **AR Baseline** | OLS on lagged PCE growth only — the benchmark |
| **LASSO** | L1-regularized regression; hard feature selection via time-series CV |
| **ElasticNet** | L1+L2 regularization; handles correlated features better than LASSO |
| **Ensemble** | Equal-weight average of LASSO + ElasticNet predictions |

---

## Feature Groups

| Group | Count | Source |
|---|---|---|
| AR lags (PCE YoY at t−1, t−2, t−3) | 3 | FRED |
| FRED predictors + rolling stats | ~50 | FRED (9 base series × transforms) |
| Google Trends YoY + rolling | ~60 | Google (6 keyword groups) |
| Calendar dummies + holiday indicator | 12 | Computed |

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Get a free FRED API key
#    https://fred.stlouisfed.org/docs/api/api_key.html
export FRED_API_KEY="your_key_here"

# 3a. Full pipeline (includes Google Trends — may be slow due to API rate limits)
python main.py

# 3b. FRED only (faster — use this first)
python main.py --no-trends
```

---

## Google Trends Rate Limits

Google Trends enforces rate limits on the `pytrends` library (~65 seconds between
requests).  The pipeline sleeps automatically between requests, so the Trends fetch
for 20+ years of data may take 20–40 minutes.  Use `--no-trends` for fast iteration.

For production use, consider caching the raw Trends download:
```python
trends_df.to_csv("output/raw_trends.csv")
# On subsequent runs, load from cache:
trends_df = pd.read_csv("output/raw_trends.csv", index_col=0, parse_dates=True)
```

---

## Project Structure

```
nowcasting/
├── main.py              Entry point — runs full pipeline; --no-trends flag
├── config.py            Series definitions, hyperparameters, publication lags
├── data_fetcher.py      FRED + Google Trends fetching, Trends window stitching
├── feature_engineer.py  Transforms, lags, rolling stats, publication-lag shifts
├── nowcaster.py         AR baseline, LASSO, ElasticNet, Ensemble models
├── backtester.py        Expanding-window pseudo-OOS backtest
├── evaluator.py         RMSE, MAE, directional accuracy, Diebold-Mariano test
├── visualizer.py        6 publication-quality matplotlib charts
├── requirements.txt
└── output/              Generated automatically on run
```

---

## References

- Diebold & Mariano (1995). Comparing Predictive Accuracy. *JBES*.
- Harvey, Leybourne & Newbold (1997). Testing the Equality of Prediction Mean Squared Errors. *IJF*.
- Choi & Varian (2012). Predicting the Present with Google Trends. *Economic Record*.
- Da, Engelberg & Gao (2011). In Search of Attention. *Journal of Finance*.
- Giannone, Reichlin & Small (2008). Nowcasting. *Journal of Monetary Economics*.

---

## Author
**Shan Xue, PhD**  
Applied Economist | Quantitative Research Scientist  
shan.xue@cgu.edu
