"""
src/agents/technical_agent.py
──────────────────────────────
Scores the technical setup for the swing-play stream.
Weight in swing score: 40%.

Input:  price + indicator data from price_collector.
Output: validated JSON with a 0–10 composite score and sub-scores.

This agent is the one the backtest and eval suite exercise, so the request
is split into build_request() / parse_output() — the Batch API path and the
live path send identical prompts and share one validator.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.agents.base import call_claude, mark_call_failed, parse_json_response

logger = logging.getLogger(__name__)

AGENT_NAME = "technical"

OUTPUT_SCHEMA = {
    "score": "float 0-10",
    "breakdown": {
        "trend_alignment": "float 0-10",
        "momentum": "float 0-10",
        "volume_confirmation": "float 0-10",
        "setup_quality": "float 0-10",
    },
    "setup_type": "one of: breakout | pullback | range | breakdown | null",
    "entry_zone": "string describing price zone for entry, or null",
    "invalidation_level": "string describing price that kills the setup, or null",
    "rationale": "string, 2-3 sentences max",
    "data_completeness": "float 0-10",
}

_NULLABLE_NUM = {"anyOf": [{"type": "number"}, {"type": "null"}]}
_NULLABLE_STR = {"anyOf": [{"type": "string"}, {"type": "null"}]}

# Enforced server-side via structured outputs, so malformed JSON can't come back.
# Range checks (0-10) are not expressible there and are applied in _validate().
JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "number"},
        "breakdown": {
            "type": "object",
            "properties": {
                "trend_alignment": _NULLABLE_NUM,
                "momentum": _NULLABLE_NUM,
                "volume_confirmation": _NULLABLE_NUM,
                "setup_quality": _NULLABLE_NUM,
            },
            "required": ["trend_alignment", "momentum", "volume_confirmation", "setup_quality"],
            "additionalProperties": False,
        },
        "setup_type": {"anyOf": [
            {"type": "string", "enum": ["breakout", "pullback", "range", "breakdown"]},
            {"type": "null"},
        ]},
        "entry_zone": _NULLABLE_STR,
        "invalidation_level": _NULLABLE_STR,
        "rationale": {"type": "string"},
        "data_completeness": _NULLABLE_NUM,
    },
    "required": ["score", "breakdown", "setup_type", "entry_zone",
                 "invalidation_level", "rationale", "data_completeness"],
    "additionalProperties": False,
}

# Everything that is identical across tickers lives in the system prompt so it
# can be served from the prompt cache; only the data varies per request.
SYSTEM_PROMPT = f"""You are a technical analyst specialising in short-term swing setups.
You receive price and indicator data and return a JSON score.
You never speculate beyond the data provided.
Never output commentary outside the JSON.

SCORING RUBRIC (each sub-score 0–10):
- trend_alignment: price > 20EMA > 200EMA and both rising = 9-10;
                   above 20EMA only = 6-8; below both = 0-4
- momentum: RSI 50-65 (healthy) = 9-10; RSI 40-50 or 65-75 = 6-8;
            RSI < 40 (weak) or > 75 (overbought) = 0-5;
            positive MACD histogram adds +1
- volume_confirmation: relative volume ≥ 1.5× on breakout day = 9-10;
                       1.0-1.5× = 6-8; < 1.0× = 0-5
- setup_quality: clean base / tight consolidation = 9-10;
                 sloppy / wide range = 4-6; no clear setup = 0-3

The composite score is your holistic 0-10 judgment.
Penalise heavily for breakdown setups (likely score 0-3).
When the rationale cites a number, use the value exactly as it appears in the data.

Return ONLY valid JSON matching this schema. If any field cannot be determined
from the data provided, set it to null. Do not infer or add commentary outside the JSON.

SCHEMA:
{json.dumps(OUTPUT_SCHEMA, indent=2)}"""

_PROMPT_TEMPLATE = """Analyse the following technical data for {ticker} and return a JSON score.

TECHNICAL DATA:
{data_json}"""


def build_request(ticker: str, data: dict[str, Any]) -> tuple[str, str]:
    """Return (prompt, system) for this ticker's technical data."""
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


def score_technical(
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
    Run the technical agent for a given ticker.

    Args:
        ticker:     Stock symbol, e.g. 'NVDA' (or an anonymised label in backtests)
        data:       Technical bundle — EMAs, RSI, MACD, relative volume, setup_type.
        model:      Override the default Claude model (used by the eval suite).
        context:    Telemetry label: live | backtest | eval.
        effort:     Override thinking effort.
        use_cache:  Serve identical requests from the local response cache.
        structured: Enforce JSON_SCHEMA server-side via structured outputs.

    Returns:
        Dict with 'score', 'breakdown', 'setup_type', 'entry_zone',
        'invalidation_level', 'rationale', 'data_completeness', 'cost_usd',
        'model' and 'latency_ms'. Returns None on API error or validation failure.
    """
    prompt, system = build_request(ticker, data)
    try:
        result = call_claude(
            prompt, system=system, agent=AGENT_NAME, model=model, context=context,
            effort=effort, use_cache=use_cache,
            output_schema=JSON_SCHEMA if structured else None,
        )
    except Exception as exc:
        logger.error("[%s] API call failed for %s: %s", AGENT_NAME, ticker, exc)
        return None

    validated = parse_output(result["content"], ticker, call_id=result.get("call_id"))
    if validated is None:
        return None

    validated["cost_usd"] = result["cost_usd"]
    validated["model"] = result.get("model", model)
    validated["latency_ms"] = result.get("latency_ms")
    validated["from_cache"] = bool(result.get("from_cache"))
    # What the call cost / took when it was actually made (cache hits report 0 above)
    validated["original_cost_usd"] = result.get("original_cost_usd", result["cost_usd"])
    validated["original_latency_ms"] = result.get("original_latency_ms", result.get("latency_ms"))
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

    valid_setups = {"breakout", "pullback", "range", "breakdown", None}
    if data.get("setup_type") not in valid_setups:
        data["setup_type"] = None

    data.setdefault("entry_zone", None)
    data.setdefault("invalidation_level", None)
    data.setdefault("data_completeness", None)
    return data


# Uniform entry point used by the backtest runner
score = score_technical
