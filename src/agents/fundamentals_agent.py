"""
src/agents/fundamentals_agent.py
─────────────────────────────────
Scores a ticker's fundamental quality for the position-play stream.
Weight in position score: 35%.

Input:  structured fundamentals bundle from FMP + EDGAR collectors.
Output: validated JSON with a 0–10 composite score and sub-scores.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.agents.base import call_claude, mark_call_failed, parse_json_response

logger = logging.getLogger(__name__)

AGENT_NAME = "fundamentals"

_NUM = {"anyOf": [{"type": "number"}, {"type": "null"}]}

OUTPUT_SCHEMA = {
    "score": "float 0-10",
    "breakdown": {
        "revenue_growth": "float 0-10",
        "margins": "float 0-10",
        "fcf_yield": "float 0-10",
        "debt_health": "float 0-10",
        "earnings_quality": "float 0-10",
    },
    "key_strengths": ["string"],
    "key_risks": ["string"],
    "rationale": "string, 2-3 sentences max",
    "data_completeness": "float 0-10 — how complete was the data provided",
}

# Enforced server-side via structured outputs; 0-10 ranges are applied in _validate().
JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "number"},
        "breakdown": {
            "type": "object",
            "properties": {k: _NUM for k in ("revenue_growth", "margins", "fcf_yield",
                                               "debt_health", "earnings_quality")},
            "required": ["revenue_growth", "margins", "fcf_yield", "debt_health", "earnings_quality"],
            "additionalProperties": False,
        },
        "key_strengths": {"type": "array", "items": {"type": "string"}},
        "key_risks": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
        "data_completeness": _NUM,
    },
    "required": ["score", "breakdown", "key_strengths", "key_risks", "rationale", "data_completeness"],
    "additionalProperties": False,
}

# Stable across tickers → lives in the (cached) system prompt; only data varies per call.
SYSTEM_PROMPT = f"""You are a fundamental equity analyst. You receive structured financial data
and return a JSON score. You never speculate beyond the data provided.
Never output commentary outside the JSON.

SCORING RUBRIC (each sub-score 0–10):
Units: every *_pct field is already a percentage (23.4 means 23.4%). "quarters" (if present)
lists up to five quarters newest first; gross_margin_change_pp compares the latest period with
the same period a year earlier. If summary.source is "mock", the data is placeholder: set
data_completeness to 0 and score every component 5.
- revenue_growth: YoY revenue growth ≥ 20% = 9-10; 10-20% = 7-8; 5-10% = 5-6; < 5% = 0-4
- margins: gross margin expanding and FCF margin > 10% = 9-10; stable = 6-8; contracting = 0-5
- fcf_yield: FCF yield ≥ 5% = 9-10; 2-5% = 6-8; < 2% = 0-5; negative = 0-2
- debt_health: net cash or D/E < 0.5 = 9-10; D/E 0.5-1.5 = 6-8; D/E > 1.5 = 0-5
- earnings_quality: beat last 4 quarters = 9-10; mixed = 5-7; misses = 0-4 (null if no data)

The composite score is your holistic 0-10 judgment — NOT a simple average.
Weight revenue_growth and fcf_yield most heavily. Use judgment where a mechanical reading
misleads (e.g. business models where a metric is structurally distorted).
When the rationale cites a number, use the value exactly as it appears in the data.

Return ONLY valid JSON matching this schema. If any field cannot be determined
from the data provided, set it to null. Do not infer or add commentary outside the JSON.

SCHEMA:
{json.dumps(OUTPUT_SCHEMA, indent=2)}"""

_PROMPT_TEMPLATE = """Analyse the following fundamental data for {ticker} and return a JSON score.

FUNDAMENTAL DATA:
{data_json}"""


def build_request(ticker: str, data: dict[str, Any]) -> tuple[str, str]:
    """Return (prompt, system) for this ticker's fundamentals."""
    prompt = _PROMPT_TEMPLATE.format(
        ticker=ticker.upper(),
        data_json=json.dumps(data, indent=2, sort_keys=True, default=str),
    )
    return prompt, SYSTEM_PROMPT


def parse_output(raw: str, ticker: str, call_id: Optional[int] = None) -> dict[str, Any] | None:
    """Parse + validate a raw model response. Returns None (and flags telemetry) on failure."""
    parsed = parse_json_response(raw, AGENT_NAME, call_id=call_id)
    if parsed is None:
        return None
    validated = _validate(parsed, ticker)
    if validated is None:
        mark_call_failed(call_id, "validation_error", "schema validation failed")
    return validated


def score_fundamentals(
    ticker: str,
    data: dict[str, Any],
    *,
    model: Optional[str] = None,
    context: str = "live",
    effort: Optional[str] = None,
    use_cache: bool = False,
    structured: bool = True,
) -> dict[str, Any] | None:
    """
    Run the fundamentals agent for a given ticker.

    Args:
        ticker:     Stock symbol (or an anonymised label in backtests)
        data:       Fundamentals input (summary, quarters, balance sheet) from the engine
        model, context, effort, use_cache, structured: as in technical_agent.score_technical

    Returns:
        Dict with 'score', 'breakdown', 'key_strengths', 'key_risks', 'rationale',
        'data_completeness', 'cost_usd' (+ model / cache metadata).
        Returns None on API error or schema validation failure.
    """
    prompt, system = build_request(ticker, data)
    try:
        result = call_claude(
            prompt, system=system, agent=AGENT_NAME, model=model, context=context,
            effort=effort, use_cache=use_cache, output_schema=JSON_SCHEMA if structured else None,
        )
    except Exception as exc:
        logger.error("[%s] API call failed for %s: %s", AGENT_NAME, ticker, exc)
        return None

    validated = parse_output(result["content"], ticker, call_id=result.get("call_id"))
    if validated is None:
        return None

    validated["cost_usd"] = result["cost_usd"]
    validated["model"] = result.get("model", model)
    validated["from_cache"] = bool(result.get("from_cache"))
    validated["original_cost_usd"] = result.get("original_cost_usd", result["cost_usd"])
    validated["original_latency_ms"] = result.get("original_latency_ms", result.get("latency_ms"))
    return validated


# Uniform entry point used by the backtest runner
score = score_fundamentals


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

    data.setdefault("key_strengths", [])
    data.setdefault("key_risks", [])
    data.setdefault("data_completeness", None)
    return data
