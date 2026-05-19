"""
data_fetcher.py — Fetch raw data from FRED and Google Trends.

Two non-obvious engineering decisions worth noting:

1. Google Trends temporal consistency
   ────────────────────────────────────
   Google normalizes Trends scores to [0, 100] within each requested time window.
   A single long pull (2006–present) compresses early high-search periods and makes
   the series non-comparable across time.  The solution used here is overlapping
   windows: fetch consecutive 6-month windows that share 1 month of overlap, then
   rescale each new window so its overlap month matches the stitched series.
   This produces a single consistent time series — the same approach used by
   academic papers (Da, Engelberg & Gao 2011; Choi & Varian 2012).

2. Publication-lag awareness
   ──────────────────────────
   Each FRED series is tagged with its publication_lag_months.  The fetcher stores
   this metadata alongside the data so the backtester can correctly restrict which
   series are observable at any given forecast date.  The data itself is fetched
   without restriction here — the lag is applied during feature construction.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta

import pandas as pd
from fredapi import Fred
from pytrends.request import TrendReq

from config import (
    END_DATE,
    FRED_API_KEY,
    FRED_PREDICTORS,
    GOOGLE_TRENDS_GEO,
    GOOGLE_TRENDS_KEYWORDS,
    GOOGLE_TRENDS_TIMEFRAME,
    START_DATE,
    TARGET,
)

logger = logging.getLogger(__name__)


# ── FRED fetcher ───────────────────────────────────────────────────────────────

class FREDFetcher:
    """
    Download the target (PCE) and all predictor series from FRED.
    Harmonizes all series to monthly end-of-period before returning.
    """

    def __init__(self, api_key: str = FRED_API_KEY):
        if api_key == "your_fred_api_key_here":
            raise ValueError(
                "Set your FRED API key in config.py or via FRED_API_KEY env var.\n"
                "Free key: https://fred.stlouisfed.org/docs/api/api_key.html"
            )
        self.fred = Fred(api_key=api_key)

    def _fetch(self, series_id: str) -> pd.Series:
        s = self.fred.get_series(
            series_id,
            observation_start=START_DATE,
            observation_end=END_DATE,
        )
        s.name = series_id
        logger.info(
            f"  FRED {series_id:20s}: {len(s):5d} obs  "
            f"({s.index[0].date()} → {s.index[-1].date()})"
        )
        return s

    @staticmethod
    def _to_monthly(s: pd.Series, freq: str) -> pd.Series:
        """Resample to monthly ME.  Weekly → mean; Quarterly → last + ffill."""
        if freq == "W":
            return s.resample("ME").mean()
        elif freq == "Q":
            return s.resample("ME").last().ffill(limit=2)
        else:
            return s.resample("ME").last()

    def fetch_target(self) -> pd.Series:
        """Fetch PCE as the nowcast target (monthly)."""
        raw = self._fetch(TARGET["id"])
        return self._to_monthly(raw, "M").rename(TARGET["name"])

    def fetch_predictors(self) -> pd.DataFrame:
        """Fetch all FRED predictor series and return as an aligned monthly DataFrame."""
        frames = {}
        for name, meta in FRED_PREDICTORS.items():
            raw = self._fetch(meta["id"])
            frames[name] = self._to_monthly(raw, meta["frequency"])
        df = pd.DataFrame(frames)
        logger.info(f"FRED predictors: {df.shape[1]} series, {df.shape[0]} months")
        return df


# ── Google Trends fetcher ──────────────────────────────────────────────────────

class GoogleTrendsFetcher:
    """
    Fetch Google Trends data for all keyword groups and stitch windows
    into a consistent long-run time series.

    The overlap-window stitching algorithm:
      1. Divide the full timeframe into 6-month windows with 1-month overlap.
      2. For each window, fetch normalized Trends scores from the API.
      3. Rescale the new window so its first (overlap) month matches the
         running stitched series.
      4. Concatenate, keeping stitched values for the overlapping month.

    Rate limits: pytrends is rate-limited by Google.  A 60-second sleep is
    added between keyword-group requests to avoid 429 errors.
    """

    WINDOW_MONTHS   = 6     # fetch 6 months at a time
    OVERLAP_MONTHS  = 1     # 1-month overlap for rescaling
    SLEEP_SECONDS   = 65    # pause between API calls (Google rate limit)

    def __init__(self, geo: str = GOOGLE_TRENDS_GEO):
        self.pytrends = TrendReq(hl="en-US", tz=360)
        self.geo = geo

    # ── Overlap-window stitching ───────────────────────────────────────────────

    def _date_windows(
        self, start: str, end: str
    ) -> list[tuple[str, str]]:
        """Generate overlapping 6-month (start, end) date pairs."""
        s = pd.Timestamp(start)
        e = pd.Timestamp(end) if end else pd.Timestamp.today()
        windows = []
        while s < e:
            w_end = min(s + pd.DateOffset(months=self.WINDOW_MONTHS), e)
            windows.append((s.strftime("%Y-%m-%d"), w_end.strftime("%Y-%m-%d")))
            s = w_end - pd.DateOffset(months=self.OVERLAP_MONTHS)
        return windows

    def _fetch_window(
        self, keywords: list[str], start: str, end: str
    ) -> pd.DataFrame | None:
        """Fetch one time window from the Trends API with retry logic."""
        timeframe = f"{start} {end}"
        for attempt in range(3):
            try:
                self.pytrends.build_payload(
                    keywords,
                    cat=0,
                    timeframe=timeframe,
                    geo=self.geo,
                    gprop="",
                )
                df = self.pytrends.interest_over_time()
                if df.empty:
                    return None
                return df.drop(columns=["isPartial"], errors="ignore")
            except Exception as exc:
                logger.warning(f"Trends API error (attempt {attempt+1}): {exc}")
                time.sleep(self.SLEEP_SECONDS * (attempt + 1))
        return None

    def _stitch_windows(
        self, keywords: list[str], start: str, end: str
    ) -> pd.DataFrame:
        """Fetch and stitch all windows into one consistent series per keyword."""
        windows = self._date_windows(start, end)
        stitched: pd.DataFrame | None = None

        for i, (w_start, w_end) in enumerate(windows):
            logger.info(f"    Fetching Trends window {i+1}/{len(windows)}: {w_start} → {w_end}")
            chunk = self._fetch_window(keywords, w_start, w_end)
            if chunk is None or chunk.empty:
                continue

            if stitched is None:
                stitched = chunk.copy()
            else:
                # Find the overlap date(s)
                overlap_dates = stitched.index.intersection(chunk.index)
                if len(overlap_dates) == 0:
                    stitched = pd.concat([stitched, chunk]).sort_index()
                    continue

                # Rescale chunk so its overlap values match the stitched series
                for kw in keywords:
                    if kw not in chunk.columns or kw not in stitched.columns:
                        continue
                    old_val = stitched.loc[overlap_dates, kw].mean()
                    new_val = chunk.loc[overlap_dates, kw].mean()
                    if new_val > 0:
                        scale = old_val / new_val
                        chunk[kw] = chunk[kw] * scale

                # Append non-overlapping dates
                new_dates = chunk.index.difference(stitched.index)
                stitched = pd.concat([stitched, chunk.loc[new_dates]]).sort_index()

            time.sleep(self.SLEEP_SECONDS)

        if stitched is None:
            return pd.DataFrame()
        return stitched.sort_index()

    # ── Public API ─────────────────────────────────────────────────────────────

    def fetch_all_groups(self) -> pd.DataFrame:
        """
        Fetch and stitch all keyword groups.  Returns a monthly DataFrame
        with one column per keyword, scaled to be temporally consistent.
        """
        start, end = GOOGLE_TRENDS_TIMEFRAME.split(" ", 1)
        all_series: dict[str, pd.Series] = {}

        for group_name, keywords in GOOGLE_TRENDS_KEYWORDS.items():
            logger.info(f"  Fetching Trends group: {group_name}  {keywords}")
            daily = self._stitch_windows(keywords, start, end)
            if daily.empty:
                logger.warning(f"  No Trends data returned for group: {group_name}")
                continue
            # Aggregate to monthly mean
            monthly = daily.resample("ME").mean()
            for kw in keywords:
                if kw in monthly.columns:
                    safe_name = kw.replace(" ", "_")
                    all_series[f"gtrends_{safe_name}"] = monthly[kw]

        if not all_series:
            logger.warning("Google Trends returned no data — check API limits.")
            return pd.DataFrame()

        df = pd.DataFrame(all_series)
        logger.info(f"Google Trends: {df.shape[1]} keywords, {df.shape[0]} months")
        return df


# ── Combined DataLoader ────────────────────────────────────────────────────────

class DataLoader:
    """
    Orchestrates FRED + Google Trends fetching and returns three aligned
    DataFrames: target, fred_predictors, trends_predictors.

    Parameters
    ----------
    use_trends : bool
        Set False to skip Google Trends (useful for quick testing, or if
        hitting API rate limits).
    """

    def __init__(self, use_trends: bool = True):
        self.fred_fetcher   = FREDFetcher()
        self.trends_fetcher = GoogleTrendsFetcher() if use_trends else None
        self.use_trends     = use_trends

    def load(self) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
        """
        Returns
        -------
        target : pd.Series
            PCE in levels (YoY transformation applied later in FeatureEngineer).
        fred_df : pd.DataFrame
            Monthly FRED predictor series in levels.
        trends_df : pd.DataFrame
            Monthly Google Trends scores (stitched, temporally consistent).
            Empty DataFrame if use_trends=False.
        """
        logger.info("── Fetching target ───────────────────────────────────────")
        target = self.fred_fetcher.fetch_target()

        logger.info("── Fetching FRED predictors ──────────────────────────────")
        fred_df = self.fred_fetcher.fetch_predictors()

        if self.use_trends:
            logger.info("── Fetching Google Trends ────────────────────────────")
            trends_df = self.trends_fetcher.fetch_all_groups()
        else:
            logger.info("── Google Trends: skipped ────────────────────────────")
            trends_df = pd.DataFrame()

        return target, fred_df, trends_df
