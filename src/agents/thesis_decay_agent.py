"""
src/agents/thesis_decay_agent.py
─────────────────────────────────
Checks whether an open position's original entry thesis still holds.
Called during periodic re-scoring of open positions (every 7 days for
position plays, every day for swing plays).

Returns a 'hold / monitor / exit' recommendation with evidence.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.agents.base import call_claude, mark_call_failed, parse_json_response

logger = logging.getLogger(__name__)

AGENT_NAME = "thesis_decay"

SYSTEM_PROMPT = """You are a position monitor analyst. You receive an original investment thesis
and current market data, and determine whether the thesis is still intact.
Be conservative: only recommend exit when there is clear evidence the thesis has broken.
Never output commentary outside the JSON."""

OUTPUT_SCHEMA = {
    "thesis_intact": "boolean",
    "confidence": "float 0-10 — how confident are you in this assessment",
    "decay_signals": ["string — specific evidence that the thesis is weakening"],
    "supporting_signals": ["string — evidence that the thesis still holds"],
    "recommendation": "one of: hold | monitor | exit",
    "rationale": "string, 2-3 sentences max",
}

_PROMPT_TEMPLATE = """Evaluate whether the following investment thesis still holds given current data.

ORIGINAL THESIS (written at entry):
{thesis}

ENTRY DATE: {entry_date}
DAYS HELD: {days_held}
ENTRY PRICE: {entry_price}
CURRENT PRICE: {current_price}
UNREALISED P&L: {pnl_pct:.1f}%

CURRENT DATA (as of today):
{current_data_json}

GUIDELINES:
- 'hold' = thesis intact, no action needed
- 'monitor' = thesis showing early stress signals, watch closely
- 'exit' = thesis clearly broken (key assumption proven wrong, fundamentals
  deteriorated, or setup invalidated)

Lean toward 'hold' if evidence is ambiguous. Only recommend 'exit' when
the data clearly contradicts the original thesis.

Return ONLY valid JSON matching this schema. If any field cannot be determined
from the data provided, set it to null. Do not infer or add commentary outside the JSON.

SCHEMA:
{schema_json}"""


def check_thesis_decay(
    ticker: str,
    thesis: str,
    entry_date: str,
    days_held: int,
    entry_price: float,
    current_price: float,
    current_data: dict[str, Any],
) -> dict[str, Any] | None:
    """
    Evaluate whether an open position's thesis still holds.

    Args:
        ticker:        Stock symbol
        thesis:        Original 1-2 sentence thesis written at entry
        entry_date:    ISO date string of entry
        days_held:     Number of calendar days since entry
        entry_price:   Price at entry
        current_price: Latest price
        current_data:  Fresh data bundle (same shape as used by other agents)

    Returns:
        Dict with 'thesis_intact', 'confidence', 'decay_signals',
        'supporting_signals', 'recommendation', 'rationale', and 'cost_usd'.
        Returns None on API error or validation failure.
    """
    pnl_pct = (current_price - entry_price) / entry_price * 100

    prompt = _PROMPT_TEMPLATE.format(
        thesis=thesis,
        entry_date=entry_date,
        days_held=days_held,
        entry_price=entry_price,
        current_price=current_price,
        pnl_pct=pnl_pct,
        current_data_json=json.dumps(current_data, indent=2),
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
    """Ensure required keys; coerce types."""
    required = {"thesis_intact", "recommendation", "rationale"}
    missing = required - data.keys()
    if missing:
        logger.error("[%s] Missing keys for %s: %s", AGENT_NAME, ticker, missing)
        return None

    # Coerce thesis_intact to bool
    intact = data.get("thesis_intact")
    if isinstance(intact, str):
        data["thesis_intact"] = intact.lower() in ("true", "1", "yes")
    elif intact is not None:
        data["thesis_intact"] = bool(intact)

    valid_recs = {"hold", "monitor", "exit"}
    if data.get("recommendation") not in valid_recs:
        logger.error("[%s] Invalid recommendation for %s: %r", AGENT_NAME, ticker,
                     data.get("recommendation"))
        return None

    confidence = data.get("confidence")
    if confidence is not None:
        try:
            data["confidence"] = max(0.0, min(10.0, float(confidence)))
        except (TypeError, ValueError):
            data["confidence"] = None

    data.setdefault("decay_signals", [])
    data.setdefault("supporting_signals", [])
    return data
