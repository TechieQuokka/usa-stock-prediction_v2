"""
models/chronos_runner.py
Runs Amazon Chronos-T5-Large for mid and micro time horizons only.

Chronos uses probabilistic sampling — quantiles are computed from posterior
samples, yielding more realistic forecast distributions than fixed quantile
heads (avoids the mean-prediction collapse seen in TimesFM).

Forecast output per horizon:
  {
    "horizon":      "mid" | "micro",
    "context_len":  int,
    "forecast_len": int,
    "dates":        List[str],
    "q10":          List[float],   # 10th-percentile band
    "q50":          List[float],   # median forecast
    "q90":          List[float],   # 90th-percentile band
    "last_close":   float,
  }
"""

from __future__ import annotations

import gc
from datetime import timedelta
from typing import List

import numpy as np
import pandas as pd
import torch
from chronos import ChronosPipeline


_CHRONOS_REPO = "amazon/chronos-t5-large"
_MAX_CONTEXT  = 512   # Chronos-T5-Large encoder hard limit


def _future_dates(last_date: pd.Timestamp, n: int) -> List[str]:
    """Returns n business-day date strings after last_date."""
    dates   = []
    current = last_date
    while len(dates) < n:
        current = current + timedelta(days=1)
        if current.weekday() < 5:
            dates.append(current.strftime("%Y-%m-%d"))
    return dates


class ChronosRunner:
    """
    Loads Chronos-T5-Large once and runs mid / micro forecasts sequentially.
    The model is released from memory after both forecasts are complete.

    Parameters
    ----------
    repo : str
        HuggingFace repo id (resolved from local cache automatically).
    mid_context : int
        Number of trading days used as context for the mid horizon.
    micro_context : int
        Number of trading days used as context for the micro horizon.
    mid_horizon : int
        Forecast length (trading days) for the mid horizon.
    micro_horizon : int
        Forecast length (trading days) for the micro horizon.
    num_samples : int
        Posterior samples to draw per forecast.
        More samples → more stable quantile estimates (200 recommended).
    """

    def __init__(
        self,
        repo: str          = _CHRONOS_REPO,
        mid_context: int   = 120,
        micro_context: int = 60,
        mid_horizon: int   = 20,
        micro_horizon: int = 5,
        num_samples: int   = 200,
    ) -> None:
        self.repo          = repo
        self.mid_context   = min(mid_context,   _MAX_CONTEXT)
        self.micro_context = min(micro_context, _MAX_CONTEXT)
        self.mid_horizon   = mid_horizon
        self.micro_horizon = micro_horizon
        self.num_samples   = num_samples
        self._pipeline: ChronosPipeline | None = None

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def run_all(self, ohlcv: dict[str, pd.DataFrame]) -> dict[str, dict]:
        """
        Runs mid and micro forecasts. Returns dict keyed by horizon name.
        Model is loaded once and released after both calls.
        """
        self._load_model()
        try:
            results = {
                "mid":   self._forecast(ohlcv["mid"],   "mid",
                                        self.mid_context,   self.mid_horizon),
                "micro": self._forecast(ohlcv["micro"], "micro",
                                        self.micro_context, self.micro_horizon),
            }
        finally:
            self._release_model()
        return results

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        device_map = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Chronos] Loading Chronos-T5-Large on {device_map}...")
        self._pipeline = ChronosPipeline.from_pretrained(
            self.repo,
            device_map=device_map,
            dtype=torch.float32,
        )
        print("[Chronos] Model loaded.")

    def _release_model(self) -> None:
        del self._pipeline
        self._pipeline = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[Chronos] Model released from memory.")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _forecast(
        self,
        df: pd.DataFrame,
        horizon_name: str,
        context_len: int,
        forecast_len: int,
    ) -> dict:
        print(f"[Chronos] horizon={horizon_name}  "
              f"context={context_len}  forecast={forecast_len}  "
              f"samples={self.num_samples}")

        series = df["Close"].values.astype(np.float64)
        if len(series) > context_len:
            series = series[-context_len:]

        # Shape: (1, T)
        context = torch.tensor(series, dtype=torch.float32).unsqueeze(0)

        # forecast_tensor shape: (batch=1, num_samples, forecast_len)
        forecast_tensor = self._pipeline.predict(
            context,
            prediction_length=forecast_len,
            num_samples=self.num_samples,
        )

        # samples shape: (num_samples, forecast_len)
        samples = forecast_tensor[0].numpy()

        # Compute quantiles from the posterior sample cloud
        # quantiles shape: (3, forecast_len)
        quantiles = np.quantile(samples, [0.1, 0.5, 0.9], axis=0)
        q10 = quantiles[0].tolist()
        q50 = quantiles[1].tolist()
        q90 = quantiles[2].tolist()

        last_date    = df.index[-1]
        last_close   = float(df["Close"].iloc[-1])
        future_dates = _future_dates(last_date, forecast_len)

        return {
            "horizon":      horizon_name,
            "context_len":  context_len,
            "forecast_len": forecast_len,
            "dates":        future_dates,
            "q10":          q10,
            "q50":          q50,
            "q90":          q90,
            "last_close":   last_close,
        }
