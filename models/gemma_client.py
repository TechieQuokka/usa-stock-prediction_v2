"""
models/gemma_client.py
Ollama REST API wrapper for gemma4:e4b.
The model name is fixed — changing it requires reworking the prompt strategy.

Date injection:
  Every request includes today's date in the system prompt so the model
  reasons about recency correctly without hallucinating a stale date.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Tuple

import requests

# ── 5-level categorical signal mapping ────────────────────────────────
# All analysis stages output one of these labels; code maps to float.
# LLM never outputs raw floats for adjustment signals.
SIGNAL_LABELS = (
    "STRONG_BEARISH",
    "BEARISH",
    "NEUTRAL",
    "BULLISH",
    "STRONG_BULLISH",
)

SIGNAL_TO_FLOAT: dict[str, float] = {
    "STRONG_BEARISH": -0.30,
    "BEARISH":        -0.15,
    "NEUTRAL":         0.00,
    "BULLISH":        +0.15,
    "STRONG_BULLISH": +0.30,
}
# ──────────────────────────────────────────────────────────────────────

# Fallback topics used when Gemma4 topic generation fails
_DEFAULT_MACRO_TOPICS: List[Tuple[str, str]] = [
    ("oil_price",     "oil price crude WTI Brent"),
    ("interest_rate", "Federal Reserve interest rate FOMC inflation"),
    ("geopolitics",   "war geopolitical conflict trade tariff"),
    ("us_economy",    "US economy GDP inflation CPI recession"),
    ("semiconductor", "semiconductor chip AI NVIDIA"),
    ("fx_usd",        "US dollar DXY dollar index forex"),
]

# Fixed — do not parameterise.
OLLAMA_MODEL = "gemma4:e4b"

_SYSTEM_TEMPLATE = (
    "Today is {today} (EST). "
    "You are a professional US stock market analyst. "
    "All your analysis and reasoning must be grounded in information "
    "available as of {today}. "
    "Respond only in English. "
    "When you output a final recommendation, use exactly one of: "
    "BUY / SELL / HOLD."
)


class GemmaClient:
    """
    Thin wrapper around the Ollama /api/generate endpoint.

    Parameters
    ----------
    base_url : str
        Ollama server base URL, e.g. "http://localhost:11434"
    timeout : int
        HTTP request timeout in seconds (large because generation is slow)
    """

    def __init__(self, base_url: str = "http://localhost:11434", timeout: int = 300) -> None:
        self.base_url  = base_url.rstrip("/")
        self.timeout   = timeout
        self._today    = datetime.today().strftime("%Y-%m-%d")

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def analyze(self, prompt: str) -> Dict[str, Any]:
        """
        Sends a prompt to gemma4:e4b and returns a structured dict:
          {
            "raw":            str,   # full model text
            "recommendation": str,   # BUY | SELL | HOLD
            "confidence":     int,   # 0-100
            "reasoning":      str,   # extracted reasoning block
          }
        """
        system = _SYSTEM_TEMPLATE.format(today=self._today)
        full_prompt = f"{system}\n\n{prompt}"

        raw = self._call_ollama(full_prompt)
        return self._parse_response(raw)

    def generate_macro_topics(
        self,
        stock_name: str,
        ticker: str,
        sector: str,
        industry: str,
    ) -> List[Tuple[str, str]]:
        """
        Asks Gemma4 to generate 6 macro news topics most relevant to this stock.

        Returns a list of (label, query) tuples, e.g.:
          [("ev_policy", "electric vehicle policy regulation subsidy"), ...]

        Falls back to _DEFAULT_MACRO_TOPICS on parse failure.
        """
        prompt = f"""Today is {self._today}.

You are a financial analyst specializing in US equity markets.

Generate exactly 6 macroeconomic news topics that are MOST relevant to the following company:
  Company  : {stock_name} ({ticker})
  Sector   : {sector}
  Industry : {industry}

Rules:
- Each topic must be a real macro driver that could move this stock's price.
- Avoid generic topics that apply to every stock equally.
- Prefer topics specific to this company's sector and business model.

Respond in this EXACT format — one topic per line, nothing else before or after:
TOPIC: <snake_case_label> | QUERY: <3 to 5 Google News search keywords>
TOPIC: <snake_case_label> | QUERY: <3 to 5 Google News search keywords>
TOPIC: <snake_case_label> | QUERY: <3 to 5 Google News search keywords>
TOPIC: <snake_case_label> | QUERY: <3 to 5 Google News search keywords>
TOPIC: <snake_case_label> | QUERY: <3 to 5 Google News search keywords>
TOPIC: <snake_case_label> | QUERY: <3 to 5 Google News search keywords>
"""
        raw = self._call_ollama(prompt)

        topics: List[Tuple[str, str]] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line.startswith("TOPIC:") or "| QUERY:" not in line:
                continue
            try:
                label_part, query_part = line.split("| QUERY:", 1)
                label = (
                    label_part.replace("TOPIC:", "")
                    .strip()
                    .lower()
                    .replace(" ", "_")
                    .replace("-", "_")
                )
                query = query_part.strip()
                if label and query:
                    topics.append((label, query))
            except ValueError:
                continue

        if not topics:
            print("[GemmaClient] Topic generation parse failed — using default topics.")
            return _DEFAULT_MACRO_TOPICS

        return topics[:6]

    def health_check(self) -> bool:
        """Returns True if the Ollama server is reachable."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _call_ollama_ensemble(self, prompt: str, n: int = 3) -> List[str]:
        """
        Calls _call_ollama_deep n times with the same prompt and returns
        all raw response strings.  Callers average the parsed signals to
        reduce Gemma4 non-determinism.
        """
        results = []
        for i in range(n):
            try:
                raw = self._call_ollama_deep(prompt)
                results.append(raw)
            except RuntimeError as exc:
                print(f"[GemmaClient] Ensemble call {i+1}/{n} failed: {exc}")
                results.append("")
        return results

    def _call_ollama_deep(self, prompt: str) -> str:
        """
        Extended reasoning call — higher token budget, lower temperature.
        Used for the 4-stage deep research pipeline where thorough
        step-by-step reasoning matters more than speed.
        """
        thinking_prefix = (
            "Think step by step before answering. "
            "For each major claim: state what you observe, explain the mechanism, "
            "quantify the impact where possible, consider counterarguments, "
            "then reach a calibrated conclusion. Be specific, not generic.\n\n"
        )
        full_prompt = thinking_prefix + prompt
        payload = {
            "model":  OLLAMA_MODEL,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": 0.15,
                "num_predict": 4096,
            },
        }
        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json().get("response", "")
        except requests.RequestException as exc:
            raise RuntimeError(f"[GemmaClient] Deep call failed: {exc}") from exc

    def _call_ollama(self, prompt: str) -> str:
        payload = {
            "model":  OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,   # low temperature for more deterministic analysis
                "num_predict": 2048,
            },
        }
        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json().get("response", "")
        except requests.RequestException as exc:
            raise RuntimeError(f"[GemmaClient] Ollama request failed: {exc}") from exc

    @staticmethod
    def _parse_response(raw: str) -> Dict[str, Any]:
        """
        Extracts structured fields from the raw text.
        Looks for:
          RECOMMENDATION: BUY | SELL | HOLD
          CONFIDENCE: <number>
        Falls back to searching the text if structured tags are absent.
        """
        recommendation = "HOLD"  # safe default
        confidence     = 50
        reasoning      = raw.strip()

        upper = raw.upper()

        # --- recommendation ---
        for keyword in ("BUY", "SELL", "HOLD"):
            marker = f"RECOMMENDATION: {keyword}"
            if marker in upper:
                recommendation = keyword
                break
        else:
            # fallback: check if any keyword appears prominently
            for keyword in ("BUY", "SELL", "HOLD"):
                if keyword in upper:
                    recommendation = keyword
                    break

        # --- confidence ---
        for line in raw.splitlines():
            if "CONFIDENCE" in line.upper() and ":" in line:
                try:
                    val = int("".join(filter(str.isdigit, line.split(":")[-1])))
                    if 0 <= val <= 100:
                        confidence = val
                except ValueError:
                    pass
                break

        return {
            "raw":            raw,
            "recommendation": recommendation,
            "confidence":     confidence,
            "reasoning":      reasoning,
            "model":          OLLAMA_MODEL,
            "date":           datetime.today().strftime("%Y-%m-%d"),
        }
