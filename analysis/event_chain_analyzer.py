"""
analysis/event_chain_analyzer.py
Stage 3 of the deep LLM research pipeline — the core of the news adjustment.

Two-pass approach:
  Pass 1 (quick)  : Gemma4 selects the top 5 most market-moving events
                    from all collected news.
  Pass 2 (deep)   : For each selected event, Gemma4 reasons through the
                    full causal chain and estimates per-horizon price impact.

Outputs per-horizon adjustment signals (micro / mid / macro) that are
passed to ForecastAdjuster for bounded application.

Output dict:
  {
    "adj_micro":   float,       # -1.0 to +1.0
    "adj_mid":     float,       # -1.0 to +1.0
    "adj_macro":   float,       # -1.0 to +1.0
    "confidence":  float,       # 0.0 to 1.0
    "key_chains":  List[dict],  # top event analyses
    "raw_select":  str,
  }
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from models.gemma_client import GemmaClient

_MAX_EVENTS = 5   # max events to deep-analyze


class EventChainAnalyzer:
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

    def analyze(self, news_data: Dict[str, Any]) -> Dict[str, Any]:
        stock_news = news_data.get("stock_news", [])
        macro_news = news_data.get("macro_news", {})

        # Pass 1: select top events
        selected, raw_select = self._select_top_events(stock_news, macro_news)
        if not selected:
            return {
                "adj_micro": 0.0, "adj_mid": 0.0, "adj_macro": 0.0,
                "confidence": 0.3, "key_chains": [], "raw_select": raw_select,
            }

        # Pass 2: deep causal chain per event
        chains = []
        for event_title in selected[:_MAX_EVENTS]:
            chain = self._analyze_event(event_title)
            chains.append(chain)
            print(f"    [EventChain] '{event_title[:60]}...' → "
                  f"micro={chain['micro_impact']:+.2f} "
                  f"mid={chain['mid_impact']:+.2f} "
                  f"macro={chain['macro_impact']:+.2f} "
                  f"(conf={chain['confidence']:.2f})")

        # Aggregate: confidence-weighted mean per horizon
        adj_micro, adj_mid, adj_macro, avg_conf = self._aggregate(chains)

        return {
            "adj_micro":  adj_micro,
            "adj_mid":    adj_mid,
            "adj_macro":  adj_macro,
            "confidence": avg_conf,
            "key_chains": chains,
            "raw_select": raw_select,
        }

    # ------------------------------------------------------------------
    # Pass 1: select top events
    # ------------------------------------------------------------------

    def _select_top_events(
        self,
        stock_news: List[Dict],
        macro_news: Dict[str, List[Dict]],
    ) -> tuple[List[str], str]:
        all_headlines = []
        for item in stock_news[:10]:
            all_headlines.append(f"[STOCK] {item['title']} ({item['date']})")
        for topic, items in macro_news.items():
            for item in items[:2]:
                all_headlines.append(f"[MACRO/{topic.upper()}] {item['title']} ({item['date']})")

        if not all_headlines:
            return [], ""

        headlines_block = "\n".join(f"  {i+1}. {h}" for i, h in enumerate(all_headlines))

        prompt = f"""Today is {self._today}.

Company: {self.stock_name} ({self.ticker}) | Sector: {self.sector}

From the news list below, select the {_MAX_EVENTS} events most likely to
move {self.ticker} stock price. Consider both stock-specific and macro events.

NEWS:
{headlines_block}

Respond with ONLY the headlines of the selected events, one per line, prefixed with SELECTED:
SELECTED: <exact headline>
SELECTED: <exact headline>
...
"""
        raw = self.client._call_ollama(prompt)

        selected = []
        for line in raw.splitlines():
            line = line.strip()
            if line.upper().startswith("SELECTED:"):
                title = line.split(":", 1)[1].strip()
                # Strip the [STOCK] / [MACRO/...] prefix if echoed back
                for prefix in ["[STOCK] ", "[MACRO/"]:
                    if title.startswith(prefix):
                        title = title.split("] ", 1)[-1]
                if title:
                    selected.append(title)

        return selected, raw

    # ------------------------------------------------------------------
    # Pass 2: deep causal chain for one event
    # ------------------------------------------------------------------

    def _analyze_event(self, headline: str) -> Dict[str, Any]:
        prompt = f"""Today is {self._today}.

You are an expert in event-driven equity analysis.

Event    : {headline}
Company  : {self.stock_name} ({self.ticker})
Sector   : {self.sector}
Industry : {self.industry}

Reason through the COMPLETE causal chain step by step:
1. What exactly happened or is happening?
2. What is the direct financial mechanism linking this event to {self.stock_name}?
3. Quantify the financial impact: revenue/margin/EPS effect (use % estimates).
4. How quickly does the market price this in? (days, weeks, months?)
5. Is the impact temporary (shock) or structural (lasting change)?
6. What is the net price impact for each time horizon?

Respond in this EXACT format:
EVENT_TYPE: <EARNINGS | REGULATORY | MACRO | GEOPOLITICAL | SECTOR | SENTIMENT>
MICRO_IMPACT: <float -1.0 to +1.0>    (1-week price effect)
MID_IMPACT:   <float -1.0 to +1.0>    (1-month price effect)
MACRO_IMPACT: <float -1.0 to +1.0>    (quarterly price effect)
CONFIDENCE:   <float 0.0 to 1.0>
CAUSAL_CHAIN: <concise causal path, e.g. "oil+30% → fuel cost+18% → margin-6% → EPS-14% → stock-9%">
"""
        raw = self.client._call_ollama_deep(prompt)

        chain: Dict[str, Any] = {
            "headline":     headline,
            "event_type":   "MACRO",
            "micro_impact": 0.0,
            "mid_impact":   0.0,
            "macro_impact": 0.0,
            "confidence":   0.3,
            "causal_chain": "",
            "raw":          raw,
        }

        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("EVENT_TYPE:"):
                chain["event_type"] = line.split(":", 1)[1].strip().upper()
            elif line.startswith("MICRO_IMPACT:"):
                try:
                    v = float(line.split(":", 1)[1].strip())
                    chain["micro_impact"] = max(-1.0, min(1.0, v))
                except ValueError:
                    pass
            elif line.startswith("MID_IMPACT:"):
                try:
                    v = float(line.split(":", 1)[1].strip())
                    chain["mid_impact"] = max(-1.0, min(1.0, v))
                except ValueError:
                    pass
            elif line.startswith("MACRO_IMPACT:"):
                try:
                    v = float(line.split(":", 1)[1].strip())
                    chain["macro_impact"] = max(-1.0, min(1.0, v))
                except ValueError:
                    pass
            elif line.startswith("CONFIDENCE:"):
                try:
                    v = float(line.split(":", 1)[1].strip())
                    chain["confidence"] = max(0.0, min(1.0, v))
                except ValueError:
                    pass
            elif line.startswith("CAUSAL_CHAIN:"):
                chain["causal_chain"] = line.split(":", 1)[1].strip()

        return chain

    # ------------------------------------------------------------------
    # Aggregate chains → per-horizon signals
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate(chains: List[Dict]) -> tuple[float, float, float, float]:
        if not chains:
            return 0.0, 0.0, 0.0, 0.3

        total_weight = sum(c["confidence"] for c in chains)
        if total_weight == 0:
            total_weight = len(chains)

        def weighted_mean(key: str) -> float:
            return sum(c[key] * c["confidence"] for c in chains) / total_weight

        adj_micro  = max(-1.0, min(1.0, weighted_mean("micro_impact")))
        adj_mid    = max(-1.0, min(1.0, weighted_mean("mid_impact")))
        adj_macro  = max(-1.0, min(1.0, weighted_mean("macro_impact")))
        avg_conf   = sum(c["confidence"] for c in chains) / len(chains)

        return adj_micro, adj_mid, adj_macro, avg_conf
