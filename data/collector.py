"""
data/collector.py
Fetches OHLCV data from yfinance for three time horizons:
  - macro  : ~10 years of daily bars
  - mid    : 120 trading days
  - micro  : 60 trading days  (used to derive the latest signals)
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf


def _trading_days_start(n_days: int, reference: datetime | None = None) -> datetime:
    """
    Returns a datetime approximately n_days trading days before the reference date.
    Uses a 1.5x calendar-day multiplier to account for weekends and holidays.
    """
    ref = reference or datetime.today()
    calendar_days = int(n_days * 1.5)
    return ref - timedelta(days=calendar_days)


class OHLCVCollector:
    """
    Collects OHLCV data for a single US stock ticker across three horizons.

    Parameters
    ----------
    ticker : str
        US stock ticker symbol, e.g. "AAPL"
    macro_context_days : int
        Number of trading days for the macro horizon (~10 yr = 2520)
    mid_context_days : int
        Number of trading days for the mid horizon (120)
    micro_context_days : int
        Number of trading days for the micro horizon (60)
    cache_dir : str | Path
        Directory to cache downloaded data as parquet files
    """

    def __init__(
        self,
        ticker: str,
        macro_context_days: int = 2520,
        mid_context_days: int = 120,
        micro_context_days: int = 60,
        cache_dir: str | Path = ".cache/data",
    ) -> None:
        self.ticker = ticker
        self.macro_context_days = macro_context_days
        self.mid_context_days = mid_context_days
        self.micro_context_days = micro_context_days
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._today = datetime.today()
        self._today_str = self._today.strftime("%Y%m%d")
        self._yf_ticker = yf.Ticker(ticker)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch_all(self) -> dict[str, pd.DataFrame]:
        """
        Returns a dict with keys 'macro', 'mid', 'micro', each a DataFrame
        with columns: Open, High, Low, Close, Volume, Change
        sorted ascending by date index.
        """
        return {
            "macro": self._fetch("macro", self.macro_context_days),
            "mid":   self._fetch("mid",   self.mid_context_days),
            "micro": self._fetch("micro", self.micro_context_days),
        }

    def get_stock_name(self) -> str:
        try:
            info = self._yf_ticker.info
            return info.get("longName") or info.get("shortName") or self.ticker
        except Exception:
            return self.ticker

    def get_stock_info(self) -> dict:
        """Returns sector, industry, and business summary for macro topic generation."""
        try:
            info = self._yf_ticker.info
            return {
                "sector":      info.get("sector", "Unknown"),
                "industry":    info.get("industry", "Unknown"),
                "description": info.get("longBusinessSummary", ""),
            }
        except Exception:
            return {"sector": "Unknown", "industry": "Unknown", "description": ""}

    def get_fundamentals(self) -> dict:
        """Returns key fundamental metrics for Stage 1 analysis."""
        try:
            info = self._yf_ticker.info
            return {
                "market_cap":      info.get("marketCap"),
                "pe_ratio":        info.get("trailingPE"),
                "forward_pe":      info.get("forwardPE"),
                "eps":             info.get("trailingEps"),
                "revenue_growth":  info.get("revenueGrowth"),
                "earnings_growth": info.get("earningsGrowth"),
                "debt_to_equity":  info.get("debtToEquity"),
                "profit_margin":   info.get("profitMargins"),
                "beta":            info.get("beta"),
                "week52_high":     info.get("fiftyTwoWeekHigh"),
                "week52_low":      info.get("fiftyTwoWeekLow"),
                "analyst_target":  info.get("targetMeanPrice"),
                "analyst_mean":    info.get("recommendationMean"),  # 1=Strong Buy ~ 5=Strong Sell
                "analyst_count":   info.get("numberOfAnalystOpinions"),
            }
        except Exception:
            return {}

    def get_vix(self) -> dict:
        """Returns current VIX level as a market fear proxy."""
        try:
            hist = yf.Ticker("^VIX").history(period="5d")
            if hist.empty:
                return {"vix": None, "vix_level": "Unknown"}
            current = round(float(hist["Close"].iloc[-1]), 2)
            level = (
                "PANIC"        if current > 40
                else "EXTREME" if current > 30
                else "HIGH"    if current > 20
                else "NORMAL"
            )
            return {"vix": current, "vix_level": level}
        except Exception:
            return {"vix": None, "vix_level": "Unknown"}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cache_path(self, horizon: str) -> Path:
        date_tag = self._today.strftime("%Y%m%d")
        return self.cache_dir / f"{self.ticker}_{horizon}_{date_tag}.parquet"

    def _fetch(self, horizon: str, n_days: int) -> pd.DataFrame:
        cache_file = self._cache_path(horizon)
        if cache_file.exists():
            return pd.read_parquet(cache_file)

        start = _trading_days_start(n_days, self._today)
        df = self._yf_ticker.history(start=start, end=self._today)

        if df is None or df.empty:
            raise ValueError(
                f"No OHLCV data returned for ticker={self.ticker} "
                f"horizon={horizon} start={start.strftime('%Y-%m-%d')} "
                f"end={self._today.strftime('%Y-%m-%d')}"
            )

        df = df.sort_index()
        # yfinance may return timezone-aware index — normalize to naive
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        # yfinance already uses English column names; keep standard columns
        keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        df = df[keep].copy()

        # Compute percentage change as 'Change' column
        df["Change"] = df["Close"].pct_change() * 100

        # Trim to exactly n_days (yfinance may return extra rows)
        if len(df) > n_days:
            df = df.iloc[-n_days:]

        df.to_parquet(cache_file)
        return df

    def describe(self) -> dict:
        """Returns a summary dict for logging / debugging."""
        return {
            "ticker": self.ticker,
            "name":   self.get_stock_name(),
            "today":  self._today_str,
            "horizons": {
                "macro": self.macro_context_days,
                "mid":   self.mid_context_days,
                "micro": self.micro_context_days,
            },
        }
