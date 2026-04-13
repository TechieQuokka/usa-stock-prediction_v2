"""
analysis/macro_regime_analyzer.py
Stage 2 of the deep LLM research pipeline.

VIX level determines the base macro adjustment deterministically.
LLM classifies macro news into a 5-level signal (ensemble 3×) and
fine-tunes the VIX base by at most ±0.05.

Output dict:
  {
    "macro_adj":          float,  # clipped [-0.20, +0.20]
    "vix_base":           float,  # VIX lookup table value
    "llm_fine_tune":      float,  # LLM contribution, clipped ±0.05
    "llm_signal":         float,  # averaged 5-level mapping (audit only)
    "confidence":         float,  # 0.75–0.90 based on ensemble agreement
    "regime":             str,   # RISK_ON | RISK_OFF | TRANSITIONAL
    "sector_sensitivity": str,   # LOW | MEDIUM | HIGH | VERY_HIGH
    "summary":            str,
    "raw":                str,
  }
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any, Dict, List

from models.gemma_client import GemmaClient, SIGNAL_TO_FLOAT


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
        # Step 1: deterministic VIX base
        vix_base = self._vix_base(vix_data)

        # Step 2: LLM ensemble (3 calls) for regime + fine-tune signal
        prompt = self._build_prompt(vix_data, macro_news, macro_topics)
        raws   = self.client._call_ollama_ensemble(prompt, n=3)
        result = self._parse_ensemble(raws)

        # Step 3: combine — LLM fine-tunes VIX base by at most ±0.05
        llm_signal    = result["llm_signal"]
        # Scale ±0.30 (max SIGNAL_TO_FLOAT) → ±0.05
        llm_fine_tune = max(-0.05, min(0.05, llm_signal * (0.05 / 0.30)))
        macro_adj     = max(-0.20, min(0.20, vix_base + llm_fine_tune))

        result["macro_adj"]    = round(macro_adj,     4)
        result["vix_base"]     = round(vix_base,      4)
        result["llm_fine_tune"] = round(llm_fine_tune, 4)
        result["raw"]          = raws[0] if raws else ""
        return result

    # ------------------------------------------------------------------
    # Deterministic VIX lookup — no LLM
    # ------------------------------------------------------------------

    @staticmethod
    def _vix_base(vix_data: Dict[str, Any]) -> float:
        vix = vix_data.get("vix")
        if vix is None:
            return 0.0
        if vix < 12:   return +0.15
        if vix < 15:   return +0.08
        if vix < 20:   return  0.00
        if vix < 25:   return -0.08
        if vix < 30:   return -0.15
        return -0.20

    # ------------------------------------------------------------------
    # Prompt — classification only, no numbers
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

Respond in this EXACT format (no extra text before or after):
REGIME: <RISK_ON | RISK_OFF | TRANSITIONAL>
SECTOR_SENSITIVITY: <LOW | MEDIUM | HIGH | VERY_HIGH>
MACRO_SIGNAL: <STRONG_BEARISH | BEARISH | NEUTRAL | BULLISH | STRONG_BULLISH>
SUMMARY: <3-4 sentences on macro regime impact for this stock>
"""

    # ------------------------------------------------------------------
    # Ensemble parser — majority vote, averaged signal
    # ------------------------------------------------------------------

    def _parse_ensemble(self, raws: List[str]) -> Dict[str, Any]:
        regimes:       List[str]   = []
        sensitivities: List[str]   = []
        llm_signals:   List[float] = []
        summary = ""

        for raw in raws:
            if not raw:
                continue
            for line in raw.splitlines():
                line = line.strip()
                if line.startswith("REGIME:"):
                    val = line.split(":", 1)[1].strip().upper()
                    if val in ("RISK_ON", "RISK_OFF", "TRANSITIONAL"):
                        regimes.append(val)
                elif line.startswith("SECTOR_SENSITIVITY:"):
                    val = line.split(":", 1)[1].strip().upper()
                    if val in ("LOW", "MEDIUM", "HIGH", "VERY_HIGH"):
                        sensitivities.append(val)
                elif line.startswith("MACRO_SIGNAL:"):
                    val = line.split(":", 1)[1].strip().upper()
                    if val in SIGNAL_TO_FLOAT:
                        llm_signals.append(SIGNAL_TO_FLOAT[val])
                elif line.startswith("SUMMARY:") and not summary:
                    summary = line.split(":", 1)[1].strip()

        def majority(lst: List[str], default: str) -> str:
            if not lst:
                return default
            return Counter(lst).most_common(1)[0][0]

        llm_signal = (sum(llm_signals) / len(llm_signals)) if llm_signals else 0.0

        # Confidence based on ensemble agreement
        if llm_signals:
            spread = max(llm_signals) - min(llm_signals)
            confidence = 0.90 if spread == 0.0 else (0.75 if spread > 0.15 else 0.82)
        else:
            confidence = 0.70

        return {
            "regime":             majority(regimes, "TRANSITIONAL"),
            "sector_sensitivity": majority(sensitivities, "MEDIUM"),
            "llm_signal":         round(llm_signal, 4),
            "confidence":         round(confidence, 3),
            "summary":            summary,
            # macro_adj, vix_base, llm_fine_tune injected by caller
        }
