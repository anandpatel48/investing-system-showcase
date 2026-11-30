"""
src/agents/macro_agent.py
──────────────────────────
Scores macro environment and sector tailwinds for position plays.
Also incorporates institutional ownership changes.
Weight in position score: 25% macro/sector + 20% institutional = effectively
this agent covers the macro/sector portion; institutional comes from EDGAR data.

Input:  macro/sector context + institutional ownership data.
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

AGENT_NAME = "macro"

SYSTEM_PROMPT = """You are a macro and sector analyst. You receive sector performance data,
institutional ownership changes, and market context, then return a JSON score.
You never speculate beyond the data provided.
Never output commentary outside the JSON."""

OUTPUT_SCHEMA = {
    "score": "float 0-10",
    "breakdown": {
        "sector_momentum": "float 0-10",
        "macro_tailwinds": "float 0-10",
        "institutional_flow": "float 0-10",
        "relative_strength": "float 0-10",
    },
    "key_themes": ["string — macro or sector themes supporting the thesis"],
    "headwinds": ["string — risks from macro or sector context"],
    "rationale": "string, 2-3 sentences max",
    "data_completeness": "float 0-10",
}

_PROMPT_TEMPLATE = """Analyse the following macro, sector, and institutional data for {ticker}
and return a JSON score.

DATA:
{data_json}

SCORING RUBRIC (each sub-score 0–10):

sector_momentum (0–10):
- Sector ETF up > 10% YTD and trending = 8-10
- Sector flat or mixed = 5-6
- Sector in confirmed downtrend = 0-3

macro_tailwinds (0–10):
- Clear macro tailwinds for this sector (e.g. AI spend, rate cuts for housing) = 8-10
- Neutral macro environment = 5
- Macro headwinds (rate pressure, regulatory risk) = 0-4

institutional_flow (0–10):
- Net institutional buying in last 90 days, large positions initiated = 8-10
- Flat institutional activity = 5
- Net institutional selling = 0-4
- Heavy insider selling = subtract 1-2 points

relative_strength (0–10):
- Stock outperforming sector and S&P500 over 3 months = 8-10
- In-line = 5
- Underperforming = 0-4

The composite score is your holistic 0-10 judgment.

Return ONLY valid JSON matching this schema. If any field cannot be determined
from the data provided, set it to null. Do not infer or add commentary outside the JSON.

SCHEMA:
{schema_json}"""


def score_macro(ticker: str, data: dict[str, Any]) -> dict[str, Any] | None:
    """
    Run the macro/sector agent for a given ticker.

    Args:
        ticker: Stock symbol, e.g. 'NVDA'
        data:   Dict with keys:
                  'sector'             — sector name and ETF performance
                  'insider_activity'   — summary from edgar_collector
                  'price_vs_sector'    — relative return vs sector ETF
                  'market_context'     — optional macro notes / news

    Returns:
        Dict with 'score', 'breakdown', 'key_themes', 'headwinds',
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

    data.setdefault("key_themes", [])
    data.setdefault("headwinds", [])
    data.setdefault("data_completeness", None)
    return data
