"""
analysis/event_chain_analyzer.py
Stage 3 of the deep LLM research pipeline.

Sliding-window approach over all collected news articles:
  1. Collect up to _MAX_ARTICLES articles (stock-specific first, then macro).
  2. Slide a window of size _WINDOW_SIZE with stride _WINDOW_STRIDE over them.
  3. Each window → one LLM call: 5-level categorical signals per horizon.
     Code maps labels to floats — LLM never outputs raw impact numbers.
  4. Per-window signals are clipped before aggregation.
  5. Position-weighted aggregation (earlier = higher relevance).
  6. Top _TOP_NARRATIVE windows by impact magnitude get causal chains
     included in the report key_chains list.

Output dict:
  {
    "adj_micro":      float,       # confidence-weighted aggregate
    "adj_mid":        float,
    "adj_macro":      float,
    "confidence":     float,
    "key_chains":     List[dict],  # top-N windows for report narrative
    "window_results": List[dict],  # all windows (for JSON archive)
  }
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Tuple

from models.gemma_client import GemmaClient, SIGNAL_TO_FLOAT

# ── Tunable constants ─────────────────────────────────────────────────
_MAX_ARTICLES  = 12   # max articles collected across stock + macro
_WINDOW_SIZE   = 3    # articles per window
_WINDOW_STRIDE = 2    # step between window starts
_TOP_NARRATIVE = 2    # top windows included in key_chains for report

# Per-window impact clips (before entering weighted average)
_CLIP = {"micro": 0.20, "mid": 0.30, "macro": 0.40}

# Relevance score by article source
_STOCK_RELEVANCE = 1.0
_MACRO_RELEVANCE = 0.70
# ──────────────────────────────────────────────────────────────────────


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

    # ------------------------------------------------------------------
    # Public entry
    # ------------------------------------------------------------------

    def analyze(self, news_data: Dict[str, Any]) -> Dict[str, Any]:
        stock_news = news_data.get("stock_news", [])
        macro_news = news_data.get("macro_news", {})

        articles = self._collect_articles(stock_news, macro_news)
        if not articles:
            return {
                "adj_micro": 0.0, "adj_mid": 0.0, "adj_macro": 0.0,
                "confidence": 0.3, "key_chains": [], "window_results": [],
            }

        windows = self._slide_windows(articles)

        window_results: List[Dict] = []
        for idx, window in enumerate(windows):
            wr = self._analyze_window(window, idx)
            window_results.append(wr)
            headlines_short = " | ".join(h[:40] for h in wr["headlines"])
            print(f"    [EventChain] Window {idx+1}/{len(windows)}: "
                  f"micro={wr['micro_val']:+.2f} "
                  f"mid={wr['mid_val']:+.2f} "
                  f"macro={wr['macro_val']:+.2f} "
                  f"(conf={wr['confidence']:.2f})")

        adj_micro, adj_mid, adj_macro, avg_conf = self._aggregate_windows(window_results)

        # Top-N windows by impact magnitude → key_chains for report
        top_n = sorted(
            window_results,
            key=lambda w: w["impact_mag"],
            reverse=True,
        )[:_TOP_NARRATIVE]

        key_chains = [
            {
                "headline":     " | ".join(w["headlines"]),
                "event_type":   w.get("event_type", "MACRO"),
                "causal_chain": w["causal_chain"],
                "micro_impact": w["micro_val"],
                "mid_impact":   w["mid_val"],
                "macro_impact": w["macro_val"],
                "confidence":   w["confidence"],
            }
            for w in top_n
        ]

        return {
            "adj_micro":      round(adj_micro,  4),
            "adj_mid":        round(adj_mid,    4),
            "adj_macro":      round(adj_macro,  4),
            "confidence":     round(avg_conf,   3),
            "key_chains":     key_chains,
            "window_results": window_results,
        }

    # ------------------------------------------------------------------
    # Article collection
    # ------------------------------------------------------------------

    def _collect_articles(
        self,
        stock_news: List[Dict],
        macro_news: Dict[str, List[Dict]],
    ) -> List[Dict]:
        articles: List[Dict] = []

        # Stock-specific news — highest relevance
        for item in stock_news:
            articles.append({
                "title":     item.get("title", ""),
                "date":      item.get("date", ""),
                "relevance": _STOCK_RELEVANCE,
                "source":    "STOCK",
            })
            if len(articles) >= _MAX_ARTICLES:
                break

        # Macro news — lower relevance, fill remaining slots
        for topic, items in macro_news.items():
            for item in items:
                if len(articles) >= _MAX_ARTICLES:
                    break
                articles.append({
                    "title":     item.get("title", ""),
                    "date":      item.get("date", ""),
                    "relevance": _MACRO_RELEVANCE,
                    "source":    f"MACRO/{topic.upper()}",
                })
            if len(articles) >= _MAX_ARTICLES:
                break

        return articles

    # ------------------------------------------------------------------
    # Sliding windows
    # ------------------------------------------------------------------

    def _slide_windows(self, articles: List[Dict]) -> List[List[Dict]]:
        windows: List[List[Dict]] = []
        i = 0
        while i < len(articles):
            window = articles[i : i + _WINDOW_SIZE]
            if window:
                windows.append(window)
            i += _WINDOW_STRIDE
        return windows

    # ------------------------------------------------------------------
    # Single window analysis — one LLM call, categorical output only
    # ------------------------------------------------------------------

    def _analyze_window(self, window: List[Dict], window_idx: int) -> Dict[str, Any]:
        headlines = [a["title"] for a in window]
        avg_relevance = sum(a["relevance"] for a in window) / len(window)

        headlines_block = "\n".join(
            f"  {i+1}. [{a['source']}] {a['title']} ({a['date']})"
            for i, a in enumerate(window)
        )

        prompt = f"""Today is {self._today}.

You are an expert in event-driven equity analysis.

Company  : {self.stock_name} ({self.ticker})
Sector   : {self.sector}
Industry : {self.industry}

=== NEWS WINDOW (analyze as a group) ===
{headlines_block}

Reason through the combined impact of these headlines step by step:
1. What is the dominant theme or narrative across these headlines?
2. What is the direct financial mechanism linking these events to {self.stock_name}?
3. How quickly does the market price this in? (days, weeks, months?)
4. Is the impact temporary (shock) or structural (lasting change)?
5. What is the net directional signal for each time horizon?

Classify the COMBINED impact on {self.ticker} using exactly these labels:
  STRONG_BEARISH | BEARISH | NEUTRAL | BULLISH | STRONG_BULLISH

Respond in this EXACT format (no extra text before or after):
EVENT_TYPE: <EARNINGS | REGULATORY | MACRO | GEOPOLITICAL | SECTOR | SENTIMENT>
MICRO_SIGNAL: <STRONG_BEARISH | BEARISH | NEUTRAL | BULLISH | STRONG_BULLISH>
MID_SIGNAL:   <STRONG_BEARISH | BEARISH | NEUTRAL | BULLISH | STRONG_BULLISH>
MACRO_SIGNAL: <STRONG_BEARISH | BEARISH | NEUTRAL | BULLISH | STRONG_BULLISH>
CONFIDENCE:   <float 0.0 to 1.0>
CAUSAL_CHAIN: <concise causal path summarizing the group impact>
"""
        raw = self.client._call_ollama_deep(prompt)

        # Parse categorical signals → floats, then clip
        result: Dict[str, Any] = {
            "window_idx":  window_idx,
            "headlines":   headlines,
            "event_type":  "MACRO",
            "micro_val":   0.0,
            "mid_val":     0.0,
            "macro_val":   0.0,
            "impact_mag":  0.0,
            "causal_chain": "",
            "confidence":  0.40,
            "raw":         raw,
        }

        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("EVENT_TYPE:"):
                result["event_type"] = line.split(":", 1)[1].strip().upper()
            elif line.startswith("MICRO_SIGNAL:"):
                label = line.split(":", 1)[1].strip().upper()
                if label in SIGNAL_TO_FLOAT:
                    v = SIGNAL_TO_FLOAT[label]
                    result["micro_val"] = max(-_CLIP["micro"], min(_CLIP["micro"], v))
            elif line.startswith("MID_SIGNAL:"):
                label = line.split(":", 1)[1].strip().upper()
                if label in SIGNAL_TO_FLOAT:
                    v = SIGNAL_TO_FLOAT[label]
                    result["mid_val"] = max(-_CLIP["mid"], min(_CLIP["mid"], v))
            elif line.startswith("MACRO_SIGNAL:"):
                label = line.split(":", 1)[1].strip().upper()
                if label in SIGNAL_TO_FLOAT:
                    v = SIGNAL_TO_FLOAT[label]
                    result["macro_val"] = max(-_CLIP["macro"], min(_CLIP["macro"], v))
            elif line.startswith("CONFIDENCE:"):
                try:
                    v = float(line.split(":", 1)[1].strip())
                    result["confidence"] = max(0.0, min(1.0, v))
                except ValueError:
                    pass
            elif line.startswith("CAUSAL_CHAIN:"):
                result["causal_chain"] = line.split(":", 1)[1].strip()

        # Modulate confidence by article relevance score
        result["confidence"] = round(result["confidence"] * avg_relevance, 3)

        result["impact_mag"] = max(
            abs(result["micro_val"]),
            abs(result["mid_val"]),
            abs(result["macro_val"]),
        )
        return result

    # ------------------------------------------------------------------
    # Position-weighted aggregation across windows
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate_windows(
        window_results: List[Dict],
    ) -> Tuple[float, float, float, float]:
        if not window_results:
            return 0.0, 0.0, 0.0, 0.3

        # Earlier windows (lower idx = more relevant articles) get higher weight
        def pos_weight(idx: int) -> float:
            return 1.0 / (idx + 1)

        total_w = sum(
            pos_weight(w["window_idx"]) * w["confidence"]
            for w in window_results
        )
        if total_w == 0:
            total_w = len(window_results)

        def wavg(key: str) -> float:
            return sum(
                pos_weight(w["window_idx"]) * w["confidence"] * w[key]
                for w in window_results
            ) / total_w

        adj_micro  = max(-1.0, min(1.0, wavg("micro_val")))
        adj_mid    = max(-1.0, min(1.0, wavg("mid_val")))
        adj_macro  = max(-1.0, min(1.0, wavg("macro_val")))
        avg_conf   = sum(w["confidence"] for w in window_results) / len(window_results)

        return adj_micro, adj_mid, adj_macro, avg_conf
