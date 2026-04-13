"""
analysis/tail_risk_analyzer.py
Stage 4 of the deep LLM research pipeline.

Synthesizes all prior research (fundamentals, macro regime, event chains)
with VIX and technical signals to assess tail risk — the probability and
potential magnitude of sudden extreme price moves (±20%+).

Key insight: we cannot predict the triggering event, but we CAN detect
elevated-risk conditions where such moves become more probable.

Output dict:
  {
    "tail_risk_score":    float,  # 0.0 (low) to 1.0 (extreme)
    "tail_risk_level":    str,   # LOW | MEDIUM | HIGH | EXTREME
    "downside_scenario":  str,   # worst-case narrative
    "upside_scenario":    str,   # best-case narrative
    "monitoring_signals": List[str],
    "confidence":         float,
    "summary":            str,
    "raw":                str,
  }
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from models.gemma_client import GemmaClient


class TailRiskAnalyzer:
    """
    Parameters
    ----------
    client : GemmaClient
    ticker : str
    stock_name : str
    """

    def __init__(self, client: GemmaClient, ticker: str, stock_name: str) -> None:
        self.client     = client
        self.ticker     = ticker
        self.stock_name = stock_name
        self._today     = datetime.today().strftime("%Y-%m-%d")

    def analyze(
        self,
        fundamental_result: Dict[str, Any],
        macro_result: Dict[str, Any],
        event_chain_result: Dict[str, Any],
        vix_data: Dict[str, Any],
        latest_signals: Dict[str, Any],
    ) -> Dict[str, Any]:
        prompt = self._build_prompt(
            fundamental_result, macro_result, event_chain_result,
            vix_data, latest_signals
        )
        raw    = self.client._call_ollama_deep(prompt)
        result = self._parse(raw)
        result["raw"] = raw
        return result

    # ------------------------------------------------------------------
    # Prompt
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        fund: Dict,
        macro: Dict,
        events: Dict,
        vix: Dict,
        signals: Dict,
    ) -> str:
        # Build key chains summary
        chains_text = ""
        for i, chain in enumerate(events.get("key_chains", [])[:3], 1):
            chains_text += (
                f"  {i}. {chain['headline'][:80]}\n"
                f"     Chain: {chain.get('causal_chain', 'N/A')}\n"
                f"     Impact: micro={chain['micro_impact']:+.2f} "
                f"mid={chain['mid_impact']:+.2f} macro={chain['macro_impact']:+.2f}\n"
            )
        if not chains_text:
            chains_text = "  No significant event chains identified.\n"

        return f"""Today is {self._today}.

You are a risk manager specializing in tail risk and extreme market events.
Assess the probability of sudden large price moves (±20%+) for {self.stock_name} ({self.ticker}).

=== SYNTHESIZED RESEARCH FROM STAGES 1-3 ===

[Fundamentals]
  Health Adjustment   : {fund.get('health_adj', 0):+.2f}  (confidence: {fund.get('confidence', 0):.2f})
  Growth Trajectory   : {fund.get('growth_trajectory', 'N/A')}
  Risk Level          : {fund.get('risk_level', 'N/A')}
  Summary             : {fund.get('summary', 'N/A')}

[Macro Regime]
  Regime              : {macro.get('regime', 'N/A')}
  Sector Sensitivity  : {macro.get('sector_sensitivity', 'N/A')}
  Macro Adjustment    : {macro.get('macro_adj', 0):+.2f}  (confidence: {macro.get('confidence', 0):.2f})
  Summary             : {macro.get('summary', 'N/A')}

[Key Event Chains]
{chains_text}
[Market Fear Gauge]
  VIX                 : {vix.get('vix', 'N/A')} ({vix.get('vix_level', 'N/A')})

[Technical Signals (latest)]
  Close               : ${signals.get('close', 0):,.2f}
  RSI(14)             : {signals.get('RSI_14', 'N/A')}
  MACD Histogram      : {signals.get('MACD_hist', 'N/A')}
  ATR(14)             : {signals.get('ATR_14', 'N/A')}

Assess tail risk step by step:
1. Are multiple negative signals converging simultaneously? (compounding risk)
2. Does elevated/low VIX signal complacency or fear? What is the contrarian read?
3. Are technical signals (RSI, MACD) showing exhaustion or breakdown patterns?
4. What historical analogs apply to this setup? (e.g., 2020 COVID crash, 2022 rate shock)
5. What single event could cause a sudden 20%+ drop? What could cause a 20%+ surge?
6. What early warning signals should be actively monitored?

Respond in this EXACT format:
TAIL_RISK_SCORE: <float 0.0 to 1.0>
TAIL_RISK_LEVEL: <LOW | MEDIUM | HIGH | EXTREME>
DOWNSIDE_SCENARIO: <1-2 sentences on worst-case trigger and magnitude>
UPSIDE_SCENARIO: <1-2 sentences on best-case trigger and magnitude>
MONITORING_SIGNALS: <comma-separated list of specific things to watch>
CONFIDENCE: <float 0.0 to 1.0>
SUMMARY: <2-3 sentences on overall tail risk assessment>
"""

    # ------------------------------------------------------------------
    # Parser
    # ------------------------------------------------------------------

    def _parse(self, raw: str) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "tail_risk_score":    0.3,
            "tail_risk_level":    "MEDIUM",
            "downside_scenario":  "",
            "upside_scenario":    "",
            "monitoring_signals": [],
            "confidence":         0.5,
            "summary":            "",
        }
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("TAIL_RISK_SCORE:"):
                try:
                    v = float(line.split(":", 1)[1].strip())
                    result["tail_risk_score"] = max(0.0, min(1.0, v))
                except ValueError:
                    pass
            elif line.startswith("TAIL_RISK_LEVEL:"):
                val = line.split(":", 1)[1].strip().upper()
                if val in ("LOW", "MEDIUM", "HIGH", "EXTREME"):
                    result["tail_risk_level"] = val
            elif line.startswith("DOWNSIDE_SCENARIO:"):
                result["downside_scenario"] = line.split(":", 1)[1].strip()
            elif line.startswith("UPSIDE_SCENARIO:"):
                result["upside_scenario"] = line.split(":", 1)[1].strip()
            elif line.startswith("MONITORING_SIGNALS:"):
                signals_str = line.split(":", 1)[1].strip()
                result["monitoring_signals"] = [
                    s.strip() for s in signals_str.split(",") if s.strip()
                ]
            elif line.startswith("CONFIDENCE:"):
                try:
                    v = float(line.split(":", 1)[1].strip())
                    result["confidence"] = max(0.0, min(1.0, v))
                except ValueError:
                    pass
            elif line.startswith("SUMMARY:"):
                result["summary"] = line.split(":", 1)[1].strip()
        return result
