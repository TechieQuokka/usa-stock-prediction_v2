"""
analysis/forecast_adjuster.py
Pure-math bounded adjustment of TimesFM forecasts.  No LLM calls here.

Changes vs. previous version:
  1. Per-horizon caps: micro ±5%, mid ±10%, macro ±15%
     (tighter on short horizons where LLM noise is most dangerous)
  2. Disagreement dampening: when Stage 1/2/3 signals conflict,
     the total adjustment shrinks proportionally to consensus.
  3. meta dict now includes consensus_ratio per horizon.

Adjustment formula per horizon:
  raw_adj          = Σ weight_i × stage_signal_i
  consensus_ratio  = |Σ sign(stage_i)| / N   (0=chaos, 1=all agree)
  conf_adj         = raw_adj × mean(stage_confidences) × consensus_ratio
  final            = clip(conf_adj, -MAX_ADJ[horizon], +MAX_ADJ[horizon])

  Q50_new  = Q50 × (1 + final)
  Q10_new  = Q10 × (1 + final − tail_score × TAIL_DOWNSIDE_EXTRA)
  Q90_new  = Q90 × (1 + final + tail_score × TAIL_UPSIDE_EXTRA)
"""

from __future__ import annotations

import math
from statistics import mean
from typing import Any, Dict

# ── Per-horizon hard caps ─────────────────────────────────────────────
MAX_ADJ: Dict[str, float] = {
    "micro": 0.05,   # ±5%  — short horizon: LLM noise most dangerous
    "mid":   0.10,   # ±10%
    "macro": 0.15,   # ±15% — quarterly: structural signals worth more weight
}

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
HORIZON_EVENT_SCALE = {
    "micro": 1.20,
    "mid":   1.00,
    "macro": 0.60,
}
# ──────────────────────────────────────────────────────────────────────


def _sign(x: float) -> int:
    if x > 0: return 1
    if x < 0: return -1
    return 0


class ForecastAdjuster:
    """
    Applies bounded, confidence-weighted, consensus-dampened LLM adjustments
    to TimesFM forecasts.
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
          "meta":        dict[horizon → {raw_adj, final_adj, confidence,
                                          capped, consensus_ratio}],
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

        avg_conf = mean([fund_conf, macro_conf, event_conf, tail_conf])

        # ── Disagreement dampening (computed once, applied to all horizons) ──
        # tail_signal always negative — exclude it from consensus check
        stage_signals = [s for s in [fund_adj, macro_adj] if s != 0.0]
        # We'll add the horizon-specific event_adj per loop below
        # For the static two-stage check:
        static_consensus = (
            abs(sum(_sign(s) for s in stage_signals)) / len(stage_signals)
            if stage_signals else 1.0
        )

        adjusted: Dict[str, Dict] = {}
        meta: Dict[str, Dict]     = {}

        for horizon, fc in forecasts.items():
            cap = MAX_ADJ.get(horizon, 0.15)

            event_adj        = event_chain_result.get(f"adj_{horizon}", 0.0)
            event_adj_scaled = event_adj * HORIZON_EVENT_SCALE.get(horizon, 1.0)

            # tail risk always nudges toward caution (negative contribution)
            tail_signal = -(tail_score * 0.5)

            raw_adj = (
                WEIGHTS["fundamental"] * fund_adj
                + WEIGHTS["macro"]       * macro_adj
                + WEIGHTS["event_chain"] * event_adj_scaled
                + WEIGHTS["tail_risk"]   * tail_signal
            )

            # Include event signal in consensus for this horizon
            horizon_signals = [s for s in [fund_adj, macro_adj, event_adj] if s != 0.0]
            if horizon_signals:
                consensus_ratio = (
                    abs(sum(_sign(s) for s in horizon_signals)) / len(horizon_signals)
                )
            else:
                consensus_ratio = 1.0

            conf_adj  = raw_adj * avg_conf * consensus_ratio
            final_adj = max(-cap, min(cap, conf_adj))

            q50 = fc["q50"]
            q10 = fc["q10"]
            q90 = fc["q90"]

            q50_new = [v * (1 + final_adj) for v in q50]
            q10_new = [v * (1 + final_adj - tail_score * TAIL_DOWNSIDE_EXTRA) for v in q10]
            q90_new = [v * (1 + final_adj + tail_score * TAIL_UPSIDE_EXTRA)   for v in q90]

            adjusted[horizon] = {
                **fc,
                "q50": q50_new,
                "q10": q10_new,
                "q90": q90_new,
                "q50_original": q50,
                "q10_original": q10,
                "q90_original": q90,
            }
            meta[horizon] = {
                "raw_adj":        round(raw_adj,        4),
                "final_adj":      round(final_adj,      4),
                "confidence":     round(avg_conf,        3),
                "consensus_ratio": round(consensus_ratio, 3),
                "capped":         abs(conf_adj) > cap,
                "cap":            cap,
            }

        summary_parts = []
        for h, m in meta.items():
            pct      = m["final_adj"] * 100
            cap_pct  = m["cap"] * 100
            cap_note = f" [capped ±{cap_pct:.0f}%]" if m["capped"] else ""
            cons     = m["consensus_ratio"]
            summary_parts.append(
                f"{h}: {pct:+.1f}%{cap_note} (conf={m['confidence']:.2f} consensus={cons:.2f})"
            )

        return {
            "adjusted":   adjusted,
            "meta":       meta,
            "tail_score": tail_score,
            "summary":    " | ".join(summary_parts),
        }
