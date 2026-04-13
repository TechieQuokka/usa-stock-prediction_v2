"""
analysis/macro_regime_analyzer.py
Stage 2 of the deep LLM research pipeline.

Identifies the current macro regime and assesses how sensitive this specific
stock/sector is to that regime. Uses VIX + macro news context.

Output dict:
  {
    "macro_adj":          float,  # -1.0 to +1.0
    "confidence":         float,  # 0.0 to 1.0
    "regime":             str,   # RISK_ON | RISK_OFF | TRANSITIONAL
    "sector_sensitivity": str,   # LOW | MEDIUM | HIGH | VERY_HIGH
    "summary":            str,
    "raw":                str,
  }
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from models.gemma_client import GemmaClient


class MacroRegimeAnalyzer:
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

    def analyze(
        self,
        vix_data: Dict[str, Any],
        macro_news: Dict[str, List[Dict]],
        macro_topics: List[tuple],
    ) -> Dict[str, Any]:
        prompt = self._build_prompt(vix_data, macro_news, macro_topics)
        raw    = self.client._call_ollama_deep(prompt)
        result = self._parse(raw)
        result["raw"] = raw
        return result

    # ------------------------------------------------------------------
    # Prompt
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        vix_data: Dict,
        macro_news: Dict[str, List[Dict]],
        macro_topics: List[tuple],
    ) -> str:
        vix_str = (
            f"{vix_data['vix']} ({vix_data['vix_level']})"
            if vix_data.get("vix") else "N/A"
        )

        # Build macro news digest (top headline per topic)
        topic_label_map = {label: label.replace("_", " ").title() for label, _ in macro_topics}
        news_digest = []
        for label, items in macro_news.items():
            if items:
                headline = items[0]["title"]
                display  = topic_label_map.get(label, label)
                news_digest.append(f"  [{display}] {headline}")
        news_block = "\n".join(news_digest) if news_digest else "  No macro news available."

        return f"""Today is {self._today}.

You are a macro economist assessing the current market regime.

Company  : {self.stock_name} ({self.ticker})
Sector   : {self.sector}
Industry : {self.industry}

=== MARKET CONDITIONS ===
  VIX (Fear Index) : {vix_str}
    (Normal <20 | High 20-30 | Extreme 30-40 | Panic >40)

=== MACRO NEWS HEADLINES (most recent per topic) ===
{news_block}

Analyze step by step:
1. Based on VIX and macro headlines, what regime are we in (risk-on/off)?
2. How sensitive is the {self.sector} sector to this specific regime?
3. Are rates, dollar, and commodity trends helping or hurting this stock?
4. What macro tailwinds and headwinds are most relevant to {self.stock_name}?
5. Is the current regime likely to persist or shift in the next 1-3 months?

Respond in this EXACT format:
REGIME: <RISK_ON | RISK_OFF | TRANSITIONAL>
SECTOR_SENSITIVITY: <LOW | MEDIUM | HIGH | VERY_HIGH>
MACRO_ADJUSTMENT: <float from -1.0 (strong headwind) to +1.0 (strong tailwind)>
CONFIDENCE: <float from 0.0 to 1.0>
SUMMARY: <3-4 sentences on macro regime impact for this stock>
"""

    # ------------------------------------------------------------------
    # Parser
    # ------------------------------------------------------------------

    def _parse(self, raw: str) -> Dict[str, Any]:
        result = {
            "macro_adj":          0.0,
            "confidence":         0.5,
            "regime":             "TRANSITIONAL",
            "sector_sensitivity": "MEDIUM",
            "summary":            "",
        }
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("REGIME:"):
                val = line.split(":", 1)[1].strip().upper()
                if val in ("RISK_ON", "RISK_OFF", "TRANSITIONAL"):
                    result["regime"] = val
            elif line.startswith("SECTOR_SENSITIVITY:"):
                val = line.split(":", 1)[1].strip().upper()
                if val in ("LOW", "MEDIUM", "HIGH", "VERY_HIGH"):
                    result["sector_sensitivity"] = val
            elif line.startswith("MACRO_ADJUSTMENT:"):
                try:
                    v = float(line.split(":", 1)[1].strip())
                    result["macro_adj"] = max(-1.0, min(1.0, v))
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
