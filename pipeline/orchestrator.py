"""
pipeline/orchestrator.py
Coordinates the full deep-research prediction pipeline.

Step 1   Collect OHLCV + Fundamentals + VIX  (yfinance)
Step 2   Generate ticker-specific macro topics (Gemma4)
         → Fetch news (Google News RSS)
Step 3   Compute technical indicators
Step 4   TimesFM baseline prediction  (GPU)
Step 5   Release TimesFM from GPU
Step 6   Build TimesFM context blocks (text for LLM)
Step 7   [Stage 1] Fundamental analysis        — deep LLM
Step 8   [Stage 2] Macro regime analysis       — deep LLM
Step 9   [Stage 3] Event causal chain analysis — deep LLM (multiple calls)
Step 10  [Stage 4] Tail risk assessment        — deep LLM
Step 11  Apply bounded forecast adjustment     (pure math, ±15% cap)
Step 12  Gemma4 final investment judgment
Step 13  Generate Plotly charts
Step 14  Write .txt summary report             — Gemma4 narrative
Step 15  Save JSON report
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from config.settings import Settings
from data.collector import OHLCVCollector
from data.news_fetcher import NewsFetcher
from data.preprocessor import Preprocessor
from models.timesfm_runner import TimesFMRunner
from models.gemma_client import GemmaClient
from analysis.macro_analyzer import MacroAnalyzer
from analysis.mid_analyzer import MidAnalyzer
from analysis.micro_analyzer import MicroAnalyzer
from analysis.news_analyzer import NewsAnalyzer
from analysis.fundamental_analyzer import FundamentalAnalyzer
from analysis.macro_regime_analyzer import MacroRegimeAnalyzer
from analysis.event_chain_analyzer import EventChainAnalyzer
from analysis.tail_risk_analyzer import TailRiskAnalyzer
from analysis.forecast_adjuster import ForecastAdjuster
from visualization.charts import ChartBuilder
from pipeline.report_writer import ReportWriter


class Orchestrator:
    """
    Parameters
    ----------
    ticker : str
        US stock ticker symbol (e.g. "TSLA")
    settings : Settings
        Loaded from config.toml
    output_dir : str | Path | None
        Override the default reports directory from settings
    """

    def __init__(
        self,
        ticker: str,
        settings: Settings,
        output_dir: str | Path | None = None,
    ) -> None:
        self.ticker   = ticker
        self.cfg      = settings
        # Each output type gets its own directory
        base          = Path(output_dir) if output_dir else None
        self.json_dir = (base / "json"   if base else Path(settings.output.json_dir))
        self.txt_dir  = (base / "txt"    if base else Path(settings.output.txt_dir))
        self.json_dir.mkdir(parents=True, exist_ok=True)
        self.txt_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Main entry
    # ------------------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        today = datetime.today().strftime("%Y-%m-%d")
        print(f"\n{'='*60}")
        print(f"  US Stock Prediction Pipeline  (Deep Research Mode)")
        print(f"  Ticker : {self.ticker}")
        print(f"  Date   : {today}")
        print(f"{'='*60}\n")

        # ----------------------------------------------------------
        # Step 1: OHLCV + Fundamentals + VIX
        # ----------------------------------------------------------
        print("[Step 1/15] Collecting OHLCV, Fundamentals & VIX...")
        collector = OHLCVCollector(
            ticker=self.ticker,
            macro_context_days=self.cfg.timesfm.macro_context_days,
            mid_context_days=self.cfg.timesfm.mid_context_days,
            micro_context_days=self.cfg.timesfm.micro_context_days,
            cache_dir=self.cfg.data.cache_dir,
        )
        ohlcv_raw    = collector.fetch_all()
        stock_name   = collector.get_stock_name()
        stock_info   = collector.get_stock_info()
        fundamentals = collector.get_fundamentals()
        vix_data     = collector.get_vix()

        print(f"  Stock name : {stock_name}")
        print(f"  Sector     : {stock_info['sector']}  |  Industry: {stock_info['industry']}")
        print(f"  VIX        : {vix_data.get('vix', 'N/A')} ({vix_data.get('vix_level', 'N/A')})")
        for h, df in ohlcv_raw.items():
            print(f"  {h:6s}   : {len(df)} rows  "
                  f"({str(df.index[0].date())} ~ {str(df.index[-1].date())})")

        # ----------------------------------------------------------
        # Step 2: Macro topics (Gemma4) → News (Google RSS)
        # ----------------------------------------------------------
        print("\n[Step 2/15] Generating macro topics + Fetching news...")
        gemma_client = GemmaClient(base_url=self.cfg.model.ollama_base_url)
        if not gemma_client.health_check():
            raise RuntimeError(
                f"Ollama server not reachable at {self.cfg.model.ollama_base_url}"
            )

        macro_topics = gemma_client.generate_macro_topics(
            stock_name=stock_name,
            ticker=self.ticker,
            sector=stock_info["sector"],
            industry=stock_info["industry"],
        )
        print(f"  Generated {len(macro_topics)} macro topics:")
        for label, query in macro_topics:
            print(f"    [{label}] → \"{query}\"")

        news_fetcher = NewsFetcher(
            stock_name=stock_name,
            ticker=self.ticker,
            macro_topics=macro_topics,
            max_stock_news=self.cfg.scraping.max_news_items,
            max_macro_per_topic=3,
            delay_sec=self.cfg.scraping.request_delay_sec,
            timeout=self.cfg.scraping.request_timeout,
        )
        news_data = news_fetcher.fetch_all()
        n_stock = len(news_data.get("stock_news", []))
        n_macro = sum(len(v) for v in news_data.get("macro_news", {}).values())
        print(f"  Stock news : {n_stock} items")
        print(f"  Macro news : {n_macro} items across {len(news_data.get('macro_news', {}))} topics")

        # ----------------------------------------------------------
        # Step 3: Technical indicators
        # ----------------------------------------------------------
        print("\n[Step 3/15] Computing technical indicators...")
        pp     = Preprocessor()
        ohlcv  = pp.process_all(ohlcv_raw)
        latest = Preprocessor.latest_signals(ohlcv["micro"])
        print(f"  Close=${latest['close']:,.2f}  RSI={latest['RSI_14']}  "
              f"MACD_hist={latest['MACD_hist']}")

        # ----------------------------------------------------------
        # Step 4 & 5: TimesFM baseline + GPU release
        # ----------------------------------------------------------
        print("\n[Step 4/15] Running TimesFM baseline (macro / mid / micro)...")
        runner = TimesFMRunner(
            repo=self.cfg.model.timesfm_repo,
            macro_context=self.cfg.timesfm.macro_context_days,
            mid_context=self.cfg.timesfm.mid_context_days,
            micro_context=self.cfg.timesfm.micro_context_days,
            macro_horizon=self.cfg.timesfm.macro_horizon_days,
            mid_horizon=self.cfg.timesfm.mid_horizon_days,
            micro_horizon=self.cfg.timesfm.micro_horizon_days,
        )
        forecasts_baseline = runner.run_all(ohlcv)
        print("[Step 5/15] TimesFM released from GPU.")

        # ----------------------------------------------------------
        # Step 6: Build context blocks for final LLM prompt
        # ----------------------------------------------------------
        print("\n[Step 6/15] Building analysis context blocks...")
        date_header = (
            f"[DATE ANCHOR] All data and news fetched on {today}. "
            f"Reason about the stock as of {today}.\n"
        )
        macro_ctx = MacroAnalyzer(self.ticker, stock_name).build_context(
            ohlcv["macro"], forecasts_baseline["macro"]
        )
        mid_ctx = MidAnalyzer(self.ticker, stock_name).build_context(
            ohlcv["mid"], forecasts_baseline["mid"]
        )
        micro_ctx = MicroAnalyzer(self.ticker, stock_name).build_context(
            ohlcv["micro"], forecasts_baseline["micro"]
        )

        # ----------------------------------------------------------
        # Step 7: Stage 1 — Fundamental analysis
        # ----------------------------------------------------------
        print("\n[Step 7/15] Stage 1: Fundamental analysis (deep LLM)...")
        fundamental_result = FundamentalAnalyzer(
            client=gemma_client,
            ticker=self.ticker,
            stock_name=stock_name,
            sector=stock_info["sector"],
            industry=stock_info["industry"],
        ).analyze(fundamentals)
        print(f"  Growth: {fundamental_result['growth_trajectory']}  "
              f"Risk: {fundamental_result['risk_level']}  "
              f"health_adj={fundamental_result['health_adj']:+.2f} [formula]  "
              f"llm_signal={fundamental_result.get('llm_signal', 0):+.2f}  "
              f"conf={fundamental_result['confidence']:.2f}")

        # ----------------------------------------------------------
        # Step 8: Stage 2 — Macro regime analysis
        # ----------------------------------------------------------
        print("\n[Step 8/15] Stage 2: Macro regime analysis (deep LLM)...")
        macro_result = MacroRegimeAnalyzer(
            client=gemma_client,
            ticker=self.ticker,
            stock_name=stock_name,
            sector=stock_info["sector"],
            industry=stock_info["industry"],
        ).analyze(vix_data, news_data.get("macro_news", {}), macro_topics)
        print(f"  Regime: {macro_result['regime']}  "
              f"Sensitivity: {macro_result['sector_sensitivity']}  "
              f"vix_base={macro_result['vix_base']:+.2f}  "
              f"fine_tune={macro_result['llm_fine_tune']:+.2f}  "
              f"macro_adj={macro_result['macro_adj']:+.2f}  "
              f"conf={macro_result['confidence']:.2f}")

        # ----------------------------------------------------------
        # Step 9: Stage 3 — Event causal chain analysis
        # ----------------------------------------------------------
        print("\n[Step 9/15] Stage 3: Event causal chain analysis (deep LLM)...")
        event_chain_result = EventChainAnalyzer(
            client=gemma_client,
            ticker=self.ticker,
            stock_name=stock_name,
            sector=stock_info["sector"],
            industry=stock_info["industry"],
        ).analyze(news_data)
        print(f"  adj: micro={event_chain_result['adj_micro']:+.2f}  "
              f"mid={event_chain_result['adj_mid']:+.2f}  "
              f"macro={event_chain_result['adj_macro']:+.2f}  "
              f"conf={event_chain_result['confidence']:.2f}")

        # ----------------------------------------------------------
        # Step 10: Stage 4 — Tail risk assessment
        # ----------------------------------------------------------
        print("\n[Step 10/15] Stage 4: Tail risk assessment (deep LLM)...")
        tail_risk_result = TailRiskAnalyzer(
            client=gemma_client,
            ticker=self.ticker,
            stock_name=stock_name,
        ).analyze(
            fundamental_result, macro_result, event_chain_result,
            vix_data, latest,
        )
        print(f"  Tail risk: {tail_risk_result['tail_risk_level']}  "
              f"score={tail_risk_result['tail_risk_score']:.2f}  "
              f"conf={tail_risk_result['confidence']:.2f}")

        # ----------------------------------------------------------
        # Step 11: Bounded forecast adjustment (pure math)
        # ----------------------------------------------------------
        print("\n[Step 11/15] Applying bounded forecast adjustment "
              "(per-horizon caps: micro ±5%, mid ±10%, macro ±15%)...")
        adjustment_result = ForecastAdjuster().adjust(
            forecasts=forecasts_baseline,
            fundamental_result=fundamental_result,
            macro_result=macro_result,
            event_chain_result=event_chain_result,
            tail_risk_result=tail_risk_result,
        )
        print(f"  {adjustment_result['summary']}")

        # Use adjusted forecasts downstream
        forecasts = adjustment_result["adjusted"]

        # ----------------------------------------------------------
        # Step 12: Gemma4 — final investment judgment
        # ----------------------------------------------------------
        print("\n[Step 12/15] Gemma4 final investment judgment...")

        # News sentiment analysis (Stage 1/2 from original news_analyzer)
        news_analyzer = NewsAnalyzer(gemma_client, self.ticker, stock_name)
        news_result   = news_analyzer.analyze(news_data)
        print(news_result["console_summary"])

        prompt = self._build_prompt(
            date_header, macro_ctx, mid_ctx, micro_ctx,
            latest, news_result, adjustment_result,
            fundamental_result, macro_result, tail_risk_result,
        )
        gemma_result = gemma_client.analyze(prompt)
        print(f"  Recommendation : {gemma_result['recommendation']}")
        print(f"  Confidence     : {gemma_result['confidence']}%")

        # ----------------------------------------------------------
        # Step 13: Charts (use adjusted forecasts)
        # ----------------------------------------------------------
        print("\n[Step 13/15] Generating charts...")
        chart_builder = ChartBuilder(
            ticker=self.ticker,
            stock_name=stock_name,
            output_dir=Path(self.cfg.output.charts_dir),
        )
        chart_paths = chart_builder.build_all(ohlcv, forecasts, gemma_result)

        # ----------------------------------------------------------
        # Step 14: TXT summary report
        # ----------------------------------------------------------
        print("\n[Step 14/15] Writing TXT summary report (Gemma4 narrative)...")
        txt_path = self.txt_dir / f"{self.ticker}_{today}.txt"
        ReportWriter(gemma_client, self.ticker, stock_name).write(
            output_path=txt_path,
            fundamentals=fundamentals,
            vix_data=vix_data,
            fundamental_result=fundamental_result,
            macro_result=macro_result,
            event_chain_result=event_chain_result,
            tail_risk_result=tail_risk_result,
            adjustment_result=adjustment_result,
            gemma_result=gemma_result,
            latest_signals=latest,
            news_result=news_result,
            macro_topics=macro_topics,
        )
        print(f"  Report saved : {txt_path}")

        # ----------------------------------------------------------
        # Step 15: JSON report
        # ----------------------------------------------------------
        print("\n[Step 15/15] Saving JSON report...")
        json_path = self.json_dir / f"{self.ticker}_{today}.json"
        report = {
            "ticker":       self.ticker,
            "stock_name":   stock_name,
            "date":         today,
            "stock_info":   stock_info,
            "vix":          vix_data,
            "macro_topics": macro_topics,
            "forecasts_baseline": forecasts_baseline,
            "forecasts_adjusted": forecasts,
            "adjustment": {
                "meta":       adjustment_result["meta"],
                "tail_score": adjustment_result["tail_score"],
                "summary":    adjustment_result["summary"],
            },
            "research": {
                "fundamental": {
                    k: v for k, v in fundamental_result.items() if k != "raw"
                },
                "macro_regime": {
                    k: v for k, v in macro_result.items() if k != "raw"
                },
                "event_chains": {
                    "adj_micro":      event_chain_result["adj_micro"],
                    "adj_mid":        event_chain_result["adj_mid"],
                    "adj_macro":      event_chain_result["adj_macro"],
                    "confidence":     event_chain_result["confidence"],
                    "key_chains": [
                        {k: v for k, v in c.items() if k != "raw"}
                        for c in event_chain_result.get("key_chains", [])
                    ],
                    "window_count": len(event_chain_result.get("window_results", [])),
                },
                "tail_risk": {
                    k: v for k, v in tail_risk_result.items() if k != "raw"
                },
            },
            "latest_signals": latest,
            "news": {
                "stock_news":    news_data.get("stock_news", []),
                "macro_news":    news_data.get("macro_news", {}),
                "sentiment":     news_result["stock_sentiment"],
                "sentiment_score": news_result["sentiment_score"],
                "macro_risks":   news_result["macro_risks"],
                "macro_opportunities": news_result["macro_opportunities"],
                "news_adjustment": news_result["news_recommendation_adjustment"],
            },
            "gemma": {
                "recommendation": gemma_result["recommendation"],
                "confidence":     gemma_result["confidence"],
                "reasoning":      gemma_result["reasoning"],
                "model":          gemma_result["model"],
            },
            "charts": {k: str(v) for k, v in chart_paths.items()},
            "report_txt": str(txt_path),
        }

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        print(f"  Report saved : {json_path}")

        # ----------------------------------------------------------
        # Final console summary
        # ----------------------------------------------------------
        self._print_final_summary(
            stock_name, today, gemma_result, news_result,
            tail_risk_result, adjustment_result, chart_paths, txt_path,
        )

        return report

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_prompt(
        date_header: str,
        macro_ctx: str,
        mid_ctx: str,
        micro_ctx: str,
        latest_signals: dict,
        news_result: dict,
        adjustment_result: dict,
        fundamental_result: dict,
        macro_result: dict,
        tail_risk_result: dict,
    ) -> str:
        signals_block = "[ Latest Technical Signals ]\n"
        for k, v in latest_signals.items():
            signals_block += f"  {k}: {v}\n"

        adj_meta = adjustment_result.get("meta", {})
        adj_block = (
            "[ LLM Forecast Adjustment Applied ]\n"
            f"  micro: {adj_meta.get('micro', {}).get('final_adj', 0)*100:+.1f}%  "
            f"mid: {adj_meta.get('mid', {}).get('final_adj', 0)*100:+.1f}%  "
            f"macro: {adj_meta.get('macro', {}).get('final_adj', 0)*100:+.1f}%\n"
            f"  Tail Risk Level: {tail_risk_result.get('tail_risk_level', 'N/A')}  "
            f"(score={tail_risk_result.get('tail_risk_score', 0):.2f})\n"
        )

        research_block = (
            "[ Deep Research Summary ]\n"
            f"  Fundamental: {fundamental_result.get('growth_trajectory', 'N/A')} trajectory, "
            f"health_adj={fundamental_result.get('health_adj', 0):+.2f}\n"
            f"  Macro Regime: {macro_result.get('regime', 'N/A')}, "
            f"sensitivity={macro_result.get('sector_sensitivity', 'N/A')}\n"
            f"  Tail Risk: {tail_risk_result.get('tail_risk_level', 'N/A')}\n"
            f"  Downside: {tail_risk_result.get('downside_scenario', 'N/A')}\n"
        )

        news_block = (
            f"[ News Analysis Summary ]\n"
            f"  Stock Sentiment : {news_result['stock_sentiment']} "
            f"(score: {news_result['sentiment_score']:+.2f})\n"
            f"  Event Tags      : {', '.join(news_result['stock_news_tags'])}\n"
            f"  News Adjustment : {news_result['news_recommendation_adjustment']}\n"
        )
        if news_result["macro_risks"]:
            news_block += "  Macro Risks:\n"
            for r in news_result["macro_risks"]:
                news_block += f"    - {r}\n"
        if news_result["macro_opportunities"]:
            news_block += "  Macro Opportunities:\n"
            for o in news_result["macro_opportunities"]:
                news_block += f"    + {o}\n"

        return f"""{date_header}

You are analyzing a US stock from three time perspectives simultaneously,
incorporating deep multi-stage research and adjusted quantitative forecasts.

{macro_ctx}

{mid_ctx}

{micro_ctx}

{signals_block}

{adj_block}

{research_block}

{news_block}

=== INSTRUCTIONS ===
The TimesFM forecasts above already incorporate LLM-based adjustments (bounded ±15%).
Synthesize all signals: 10-year trend, 120-day momentum, 1-week signals,
fundamentals, macro regime, event chains, tail risk, and news sentiment.

1. Identify agreements and conflicts across all horizons and research stages.
2. Pay special attention to the tail risk assessment.
3. Provide a final, calibrated recommendation.

Output in this exact format:
RECOMMENDATION: <BUY | SELL | HOLD>
CONFIDENCE: <0-100>
REASONING:
<Detailed multi-horizon + deep research synthesis>
RISKS:
<Key risk factors prioritized by severity>
"""

    # ------------------------------------------------------------------
    # Final console print
    # ------------------------------------------------------------------

    @staticmethod
    def _print_final_summary(
        stock_name: str,
        today: str,
        gemma_result: dict,
        news_result: dict,
        tail_risk_result: dict,
        adjustment_result: dict,
        chart_paths: dict,
        txt_path: Path,
    ) -> None:
        bar = "=" * 60
        rec  = gemma_result["recommendation"]
        conf = gemma_result["confidence"]
        tail = tail_risk_result.get("tail_risk_level", "N/A")
        adj_summary = adjustment_result.get("summary", "")

        rec_icon = {"BUY": "▲", "SELL": "▼", "HOLD": "■"}.get(rec, "?")
        tail_icon = {"LOW": "[·]", "MEDIUM": "[!]", "HIGH": "[!!]", "EXTREME": "[!!!]"}.get(tail, "[?]")

        print(f"\n{bar}")
        print(f"  FINAL RESULT — {stock_name} | {today}")
        print(f"{bar}")
        print(f"  Recommendation   : {rec_icon} {rec}  (Confidence: {conf}%)")
        print(f"  Tail Risk        : {tail_icon} {tail}")
        print(f"  Forecast Adj     : {adj_summary}")
        print(f"  Dashboard        → {chart_paths['dashboard']}")
        print(f"  Full Report      → {txt_path}")
        print(f"{bar}\n")
