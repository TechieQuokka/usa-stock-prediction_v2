"""
analysis/forecast_adjuster.py
Pure-math bounded adjustment of TimesFM forecasts.  No LLM calls here.

Takes adjustment signals from the 4 research stages and applies them to
Q10 / Q50 / Q90 with hard caps so LLM influence never dominates.

Adjustment formula per horizon:
  raw_adj  = Σ weight_i × stage_signal_i
  conf_adj = raw_adj × mean(stage_confidences)
  final    = clip(conf_adj, -MAX_ADJ, +MAX_ADJ)

  Q50_new  = Q50 × (1 + final)
  Q10_new  = Q10 × (1 + final − tail_score × TAIL_DOWNSIDE_EXTRA)
  Q90_new  = Q90 × (1 + final + tail_score × TAIL_UPSIDE_EXTRA)

  Asymmetric bands: downside tail is opened more than upside,
  reflecting that bad surprises tend to be larger than good ones.
"""

from __future__ import annotations

from statistics import mean
from typing import Any, Dict

# ── Tunable constants ─────────────────────────────────────────────────
MAX_ADJ            = 0.15   # hard cap: LLM can shift forecast by at most ±15 %
TAIL_DOWNSIDE_EXTRA = 0.10  # extra Q10 widening per unit of tail_risk_score
TAIL_UPSIDE_EXTRA   = 0.05  # extra Q90 widening per unit of tail_risk_score

# Stage weights (must sum to 1.0)
WEIGHTS = {
    "fundamental": 0.15,
    "macro":       0.25,
    "event_chain": 0.35,
    "tail_risk":   0.25,
}

# How much each horizon amplifies the event-chain signal
# (short-term news matters most micro, decays toward macro)
HORIZON_EVENT_SCALE = {
    "micro": 1.20,
    "mid":   1.00,
    "macro": 0.60,
}
# ──────────────────────────────────────────────────────────────────────


class ForecastAdjuster:
    """
    Applies bounded, confidence-weighted LLM adjustments to TimesFM forecasts.
    """

    def adjust(
        self,
        forecasts: Dict[str, Dict],
        fundamental_result: Dict[str, Any],
        macro_result: Dict[str, Any],
        event_chain_result: Dict[str, Any],
        tail_risk_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Parameters
        ----------
        forecasts : TimesFM output dict keyed by horizon name
        *_result  : outputs from the four analysis stages

        Returns
        -------
        {
          "adjusted":    dict[horizon → {q10, q50, q90, dates, ...}],
          "meta":        dict[horizon → {raw_adj, final_adj, confidence}],
          "tail_score":  float,
          "summary":     str,
        }
        """
        tail_score = tail_risk_result.get("tail_risk_score", 0.3)

        fund_adj  = fundamental_result.get("health_adj", 0.0)
        macro_adj = macro_result.get("macro_adj", 0.0)

        fund_conf  = fundamental_result.get("confidence", 0.5)
        macro_conf = macro_result.get("confidence", 0.5)
        event_conf = event_chain_result.get("confidence", 0.5)
        tail_conf  = tail_risk_result.get("confidence", 0.5)

        adjusted: Dict[str, Dict] = {}
        meta: Dict[str, Dict]     = {}

        for horizon, fc in forecasts.items():
            event_adj = event_chain_result.get(f"adj_{horizon}", 0.0)
            event_adj_scaled = event_adj * HORIZON_EVENT_SCALE.get(horizon, 1.0)

            # tail risk always nudges toward caution (negative contribution)
            tail_signal = -(tail_score * 0.5)

            raw_adj = (
                WEIGHTS["fundamental"] * fund_adj
                + WEIGHTS["macro"]       * macro_adj
                + WEIGHTS["event_chain"] * event_adj_scaled
                + WEIGHTS["tail_risk"]   * tail_signal
            )

            avg_conf = mean([fund_conf, macro_conf, event_conf, tail_conf])
            conf_adj = raw_adj * avg_conf

            # Hard cap
            final_adj = max(-MAX_ADJ, min(MAX_ADJ, conf_adj))

            q50 = fc["q50"]
            q10 = fc["q10"]
            q90 = fc["q90"]

            q50_new = [v * (1 + final_adj) for v in q50]
            q10_new = [v * (1 + final_adj - tail_score * TAIL_DOWNSIDE_EXTRA) for v in q10]
            q90_new = [v * (1 + final_adj + tail_score * TAIL_UPSIDE_EXTRA)   for v in q90]

            adjusted[horizon] = {
                **fc,                        # preserve dates, context_len, etc.
                "q50": q50_new,
                "q10": q10_new,
                "q90": q90_new,
                "q50_original": q50,         # keep originals for report comparison
                "q10_original": q10,
                "q90_original": q90,
            }
            meta[horizon] = {
                "raw_adj":   round(raw_adj,   4),
                "final_adj": round(final_adj, 4),
                "confidence": round(avg_conf,  3),
                "capped":    abs(raw_adj * avg_conf) > MAX_ADJ,
            }

        summary_parts = []
        for h, m in meta.items():
            pct = m["final_adj"] * 100
            cap_note = " [capped]" if m["capped"] else ""
            summary_parts.append(f"{h}: {pct:+.1f}%{cap_note} (conf={m['confidence']:.2f})")

        return {
            "adjusted":   adjusted,
            "meta":       meta,
            "tail_score": tail_score,
            "summary":    " | ".join(summary_parts),
        }
