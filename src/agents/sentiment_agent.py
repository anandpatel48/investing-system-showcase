"""
src/agents/sentiment_agent.py
──────────────────────────────
Scores social (Stocktwits) + news sentiment. Shared between position and swing streams.
Weight: 20% in position, 15% in swing.

Key design: Claude evaluates signal *quality*, not just sentiment polarity.
High-volume retail FOMO is scored lower than low-volume informed discussion.

Input:  Stocktwits messages + summary, and news articles from collectors.
Output: validated JSON with a 0–10 composite score.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.agents.base import call_claude, mark_call_failed, parse_json_response

logger = logging.getLogger(__name__)

AGENT_NAME = "sentiment"

SYSTEM_PROMPT = """You are a market sentiment analyst. You receive Stocktwits messages and news headlines
and return a JSON score. Your job is to assess signal *quality*, not just volume or polarity.
You never speculate beyond the data provided.
Never output commentary outside the JSON."""

OUTPUT_SCHEMA = {
    "score": "float 0-10",
    "breakdown": {
        "social_signal_quality": "float 0-10",
        "news_tone": "float 0-10",
        "crowd_conviction": "float 0-10",
    },
    "signal_type": "one of: informed | retail_fomo | mixed | institutional_leak | noise | null",
    "risk_flags": ["string — e.g. 'pump-and-dump language', 'earnings rumour', 'short squeeze narrative'"],
    "rationale": "string, 2-3 sentences max",
    "data_completeness": "float 0-10",
}

_PROMPT_TEMPLATE = """Analyse the following sentiment data for {ticker} and return a JSON score.

SENTIMENT DATA:
{data_json}

SCORING RUBRIC (each sub-score 0–10):

social_signal_quality (0–10):
- Data is from Stocktwits. Messages may be self-tagged Bullish/Bearish; social_summary
  gives the tagged bull_ratio, messages per hour and a spike_ratio vs the ticker's own baseline
  (null = no baseline yet). If social_summary.source is "mock", treat social data as absent.
- Assess the quality of the discussion, NOT just the bull ratio or message count
- Specific, reasoned posts (levels, numbers, catalysts) = 8-10
- Basic momentum chasing / meme content / one-liners = 2-5
- Pump-and-dump language or suspicious uniformity = 0-2
- No meaningful social data = 5 (neutral, not penalised)

news_tone (0–10):
- Positive catalysts (earnings beat, new contract, upgrade) = 8-10
- Neutral coverage = 5
- Negative catalysts (miss, downgrade, investigation) = 0-3
- No news = 5 (neutral)

crowd_conviction (0–10):
- Consistent bullish thesis across multiple independent sources = 8-10
- Mixed / contradictory signals = 4-6
- Uniformly bearish = 0-3

The composite score is your holistic 0-10 judgment.
HIGH VOLUME of low-quality posts should score LOWER than LOW VOLUME of high-quality analysis.

Return ONLY valid JSON matching this schema. If any field cannot be determined
from the data provided, set it to null. Do not infer or add commentary outside the JSON.

SCHEMA:
{schema_json}"""


def score_sentiment(ticker: str, data: dict[str, Any]) -> dict[str, Any] | None:
    """
    Run the sentiment agent for a given ticker.

    Args:
        ticker: Stock symbol, e.g. 'NVDA'
        data:   Combined bundle with keys 'social_posts' / 'social_summary' (Stocktwits)
                and 'news' (from news_collector).

    Returns:
        Dict with 'score', 'breakdown', 'signal_type', 'risk_flags',
        'rationale', 'data_completeness', and 'cost_usd'.
        Returns None on API error or validation failure.
    """
    prompt = _PROMPT_TEMPLATE.format(
        ticker=ticker.upper(),
        data_json=json.dumps(data, indent=2),
        schema_json=json.dumps(OUTPUT_SCHEMA, indent=2),
    )

    try:
        result = call_claude(prompt, system=SYSTEM_PROMPT, agent=AGENT_NAME)
    except Exception as exc:
        logger.error("[%s] API call failed for %s: %s", AGENT_NAME, ticker, exc)
        return None

    parsed = parse_json_response(result["content"], AGENT_NAME, call_id=result.get("call_id"))
    if parsed is None:
        return None

    validated = _validate(parsed, ticker)
    if validated is None:
        mark_call_failed(result.get("call_id"), "validation_error", "schema validation failed")
        return None

    validated["cost_usd"] = result["cost_usd"]
    return validated


def _validate(data: dict, ticker: str) -> dict | None:
    """Ensure required top-level keys exist; clamp score to [0, 10]."""
    required = {"score", "breakdown", "rationale"}
    missing = required - data.keys()
    if missing:
        logger.error("[%s] Missing keys for %s: %s", AGENT_NAME, ticker, missing)
        return None

    score = data.get("score")
    if score is not None:
        try:
            data["score"] = max(0.0, min(10.0, float(score)))
        except (TypeError, ValueError):
            logger.error("[%s] Invalid score value for %s: %r", AGENT_NAME, ticker, score)
            return None

    breakdown = data.get("breakdown") or {}
    for k, v in breakdown.items():
        if v is not None:
            try:
                breakdown[k] = max(0.0, min(10.0, float(v)))
            except (TypeError, ValueError):
                breakdown[k] = None

    valid_types = {"informed", "retail_fomo", "mixed", "institutional_leak", "noise", None}
    if data.get("signal_type") not in valid_types:
        data["signal_type"] = "mixed"

    data.setdefault("risk_flags", [])
    data.setdefault("data_completeness", None)
    return data
