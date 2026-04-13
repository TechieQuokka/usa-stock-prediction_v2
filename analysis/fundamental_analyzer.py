"""
analysis/fundamental_analyzer.py
Stage 1 of the deep LLM research pipeline.

Analyzes company fundamentals (valuation, growth, leverage, analyst consensus)
to produce a health adjustment signal for the forecast adjuster.

Output dict:
  {
    "health_adj":        float,  # -1.0 to +1.0
    "confidence":        float,  # 0.0 to 1.0
    "growth_trajectory": str,   # ACCELERATING | STABLE | DECELERATING | DECLINING
    "risk_level":        str,   # LOW | MEDIUM | HIGH
    "summary":           str,
    "raw":               str,
  }
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict

from models.gemma_client import GemmaClient


def _fmt(val: Any, pct: bool = False, prefix: str = "") -> str:
    if val is None:
        return "N/A"
    if pct:
        return f"{val * 100:.1f}%"
    if prefix:
        return f"{prefix}{val:,.2f}"
    return f"{val:,.2f}"


class FundamentalAnalyzer:
    """
    Parameters
    ----------
    client : GemmaClient
    ticker : str
    stock_name : str
    sector : str
    industry : str
    """

    def __init__(
        self,
        client: GemmaClient,
        ticker: str,
        stock_name: str,
        sector: str,
        industry: str,
    ) -> None:
        self.client     = client
        self.ticker     = ticker
        self.stock_name = stock_name
        self.sector     = sector
        self.industry   = industry
        self._today     = datetime.today().strftime("%Y-%m-%d")

    def analyze(self, fundamentals: Dict[str, Any]) -> Dict[str, Any]:
        prompt = self._build_prompt(fundamentals)
        raw    = self.client._call_ollama_deep(prompt)
        result = self._parse(raw)
        result["raw"] = raw
        return result

    # ------------------------------------------------------------------
    # Prompt
    # ------------------------------------------------------------------

    def _build_prompt(self, f: Dict[str, Any]) -> str:
        analyst_scale = (
            f"  Analyst Consensus : {_fmt(f.get('analyst_mean'))} "
            f"(1=Strong Buy ~ 5=Strong Sell, n={f.get('analyst_count', 'N/A')})"
        )
        return f"""Today is {self._today}.

You are a senior equity analyst conducting a deep fundamental review.

Company  : {self.stock_name} ({self.ticker})
Sector   : {self.sector}
Industry : {self.industry}

=== FUNDAMENTAL DATA ===
  Market Cap        : {_fmt(f.get('market_cap'), prefix='$')}
  Trailing P/E      : {_fmt(f.get('pe_ratio'))}
  Forward P/E       : {_fmt(f.get('forward_pe'))}
  EPS (TTM)         : {_fmt(f.get('eps'), prefix='$')}
  Revenue Growth    : {_fmt(f.get('revenue_growth'), pct=True)}
  Earnings Growth   : {_fmt(f.get('earnings_growth'), pct=True)}
  Profit Margin     : {_fmt(f.get('profit_margin'), pct=True)}
  Debt / Equity     : {_fmt(f.get('debt_to_equity'))}
  Beta              : {_fmt(f.get('beta'))}
  52-Week High      : {_fmt(f.get('week52_high'), prefix='$')}
  52-Week Low       : {_fmt(f.get('week52_low'), prefix='$')}
  Analyst Target    : {_fmt(f.get('analyst_target'), prefix='$')}
{analyst_scale}

Analyze step by step:
1. Is the stock overvalued, fairly valued, or undervalued vs. sector norms?
2. Is growth accelerating, stable, decelerating, or declining?
3. Is the balance sheet a risk or a strength?
4. What does analyst consensus imply about near-term potential?
5. Does beta suggest high or low sensitivity to market swings?

Respond in this EXACT format:
GROWTH_TRAJECTORY: <ACCELERATING | STABLE | DECELERATING | DECLINING>
RISK_LEVEL: <LOW | MEDIUM | HIGH>
HEALTH_ADJUSTMENT: <float from -1.0 (very weak) to +1.0 (very strong)>
CONFIDENCE: <float from 0.0 to 1.0>
SUMMARY: <3-4 sentences capturing key fundamental insight>
"""

    # ------------------------------------------------------------------
    # Parser
    # ------------------------------------------------------------------

    def _parse(self, raw: str) -> Dict[str, Any]:
        result = {
            "health_adj":        0.0,
            "confidence":        0.5,
            "growth_trajectory": "STABLE",
            "risk_level":        "MEDIUM",
            "summary":           "",
        }
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("GROWTH_TRAJECTORY:"):
                val = line.split(":", 1)[1].strip().upper()
                if val in ("ACCELERATING", "STABLE", "DECELERATING", "DECLINING"):
                    result["growth_trajectory"] = val
            elif line.startswith("RISK_LEVEL:"):
                val = line.split(":", 1)[1].strip().upper()
                if val in ("LOW", "MEDIUM", "HIGH"):
                    result["risk_level"] = val
            elif line.startswith("HEALTH_ADJUSTMENT:"):
                try:
                    v = float(line.split(":", 1)[1].strip())
                    result["health_adj"] = max(-1.0, min(1.0, v))
                except ValueError:
                    pass
            elif line.startswith("CONFIDENCE:"):
                try:
                    v = float(line.split(":", 1)[1].strip())
                    result["confidence"] = max(0.0, min(1.0, v))
                except ValueError:
                    pass
            elif line.startswith("SUMMARY:"):
                result["summary"] = line.split(":", 1)[1].strip()
        return result
