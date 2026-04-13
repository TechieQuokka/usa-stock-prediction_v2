"""
analysis/fundamental_analyzer.py
Stage 1 of the deep LLM research pipeline.

health_adj is computed deterministically from financial metrics via a
weighted formula — LLM never outputs the number directly.
LLM provides: trajectory classification (ensemble 3×) + narrative summary.

Output dict:
  {
    "health_adj":        float,  # formula-derived, clipped [-0.30, +0.30]
    "confidence":        float,  # fraction of financial metrics available
    "growth_trajectory": str,   # ACCELERATING | STABLE | DECELERATING | DECLINING
    "risk_level":        str,   # LOW | MEDIUM | HIGH
    "llm_signal":        float, # averaged 5-level mapping (audit only, not in math)
    "summary":           str,
    "raw":               str,
  }
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any, Dict, List

from models.gemma_client import GemmaClient, SIGNAL_TO_FLOAT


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
        # Step 1: deterministic formula — no LLM involvement
        health_adj, formula_conf = self._compute_health_adj(fundamentals)

        # Step 2: LLM ensemble (3 calls) for classification + narrative only
        prompt = self._build_prompt(fundamentals)
        raws   = self.client._call_ollama_ensemble(prompt, n=3)
        result = self._parse_ensemble(raws)

        result["health_adj"] = health_adj
        result["confidence"] = formula_conf
        result["raw"]        = raws[0] if raws else ""
        return result

    # ------------------------------------------------------------------
    # Deterministic formula — produces health_adj without LLM
    # ------------------------------------------------------------------

    def _compute_health_adj(self, f: Dict[str, Any]) -> tuple[float, float]:
        """
        Returns (health_adj, confidence).

        health_adj is a weighted sum of 4 sub-scores, each in [-1, +1],
        clipped to [-0.30, +0.30].
        confidence = fraction of the 4 metrics that are non-None (0.0–1.0).
        """
        scores: list[tuple[float, float]] = []   # (sub_score, weight)
        available = 0

        # ── EPS / Earnings growth  (weight 0.35) ──────────────────────
        eps_g = f.get("earnings_growth")
        if eps_g is not None:
            available += 1
            if   eps_g >  0.30: s =  1.0
            elif eps_g >  0.15: s =  0.60
            elif eps_g >  0.05: s =  0.25
            elif eps_g > -0.05: s =  0.00
            elif eps_g > -0.20: s = -0.40
            elif eps_g > -0.40: s = -0.70
            else:               s = -1.00
            scores.append((s, 0.35))

        # ── Revenue growth  (weight 0.25) ─────────────────────────────
        rev_g = f.get("revenue_growth")
        if rev_g is not None:
            available += 1
            if   rev_g >  0.20: s =  1.0
            elif rev_g >  0.10: s =  0.50
            elif rev_g >  0.02: s =  0.15
            elif rev_g > -0.05: s =  0.00
            elif rev_g > -0.15: s = -0.40
            else:               s = -0.80
            scores.append((s, 0.25))

        # ── PE quality — forward vs trailing  (weight 0.25) ───────────
        pe  = f.get("pe_ratio")
        fpe = f.get("forward_pe")
        if pe is not None and pe > 0:
            available += 1
            # Use forward PE if available, else trailing PE only
            ref_pe = fpe if (fpe and fpe > 0) else pe
            # Normalise: lower PE vs sector norm is better
            # Sector-agnostic heuristic thresholds
            if   ref_pe <  12: s =  1.0
            elif ref_pe <  18: s =  0.50
            elif ref_pe <  25: s =  0.15
            elif ref_pe <  40: s = -0.15
            elif ref_pe <  80: s = -0.50
            else:              s = -1.00
            # Bonus: if forward PE < trailing, market expects earnings improvement
            if fpe and pe and fpe < pe * 0.80:
                s = min(1.0, s + 0.20)
            scores.append((s, 0.25))

        # ── Debt / Equity  (weight 0.15) ──────────────────────────────
        de = f.get("debt_to_equity")
        if de is not None:
            available += 1
            # yfinance returns D/E as % (e.g. 17.76 means 17.76%)
            if   de <  30:  s =  1.0
            elif de <  80:  s =  0.50
            elif de < 150:  s =  0.00
            elif de < 300:  s = -0.40
            else:           s = -0.80
            scores.append((s, 0.15))

        if not scores:
            return 0.0, 0.0

        # Renormalize weights to sum to 1.0 given available metrics
        total_w = sum(w for _, w in scores)
        raw = sum(s * w for s, w in scores) / total_w
        health_adj = max(-0.30, min(0.30, raw * 0.30))  # scale ±1 → ±0.30

        confidence = available / 4.0   # 0.25 per available metric
        return round(health_adj, 4), round(confidence, 3)

    # ------------------------------------------------------------------
    # Prompt — classification + narrative only, no numbers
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

Respond in this EXACT format (no extra text before or after):
GROWTH_TRAJECTORY: <ACCELERATING | STABLE | DECELERATING | DECLINING>
RISK_LEVEL: <LOW | MEDIUM | HIGH>
FUNDAMENTAL_SIGNAL: <STRONG_BEARISH | BEARISH | NEUTRAL | BULLISH | STRONG_BULLISH>
SUMMARY: <3-4 sentences capturing key fundamental insight>
"""

    # ------------------------------------------------------------------
    # Ensemble parser — majority vote on labels, average on signal
    # ------------------------------------------------------------------

    def _parse_ensemble(self, raws: List[str]) -> Dict[str, Any]:
        trajectories: List[str] = []
        risk_levels:  List[str] = []
        llm_signals:  List[float] = []
        summary = ""

        for raw in raws:
            if not raw:
                continue
            for line in raw.splitlines():
                line = line.strip()
                if line.startswith("GROWTH_TRAJECTORY:"):
                    val = line.split(":", 1)[1].strip().upper()
                    if val in ("ACCELERATING", "STABLE", "DECELERATING", "DECLINING"):
                        trajectories.append(val)
                elif line.startswith("RISK_LEVEL:"):
                    val = line.split(":", 1)[1].strip().upper()
                    if val in ("LOW", "MEDIUM", "HIGH"):
                        risk_levels.append(val)
                elif line.startswith("FUNDAMENTAL_SIGNAL:"):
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

        return {
            "growth_trajectory": majority(trajectories, "STABLE"),
            "risk_level":        majority(risk_levels, "MEDIUM"),
            "llm_signal":        round(llm_signal, 4),
            "summary":           summary,
            # health_adj and confidence are injected by caller
        }
