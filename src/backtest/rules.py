"""
src/backtest/rules.py
──────────────────────
Deterministic implementation of the technical agent's scoring rubric.

This is the ablation baseline. It receives the same inputs as the LLM and
applies the same written rubric with fixed thresholds. If the LLM cannot beat
this, the LLM is adding cost without adding signal — the rubric alone would do.
"""

from typing import Any, Optional


def _trend(t: dict[str, Any]) -> float:
    price, ema20, ema200 = t.get("price"), t.get("ema20"), t.get("ema200")
    if price is None or ema20 is None:
        return 5.0
    if ema200 is None:
        return 7.0 if price > ema20 else 3.0
    if price > ema20 > ema200:
        return 9.0
    if price > ema20:
        return 7.0
    if price > ema200:
        return 5.0
    return 2.0


def _momentum(t: dict[str, Any]) -> float:
    rsi = t.get("rsi_14")
    if rsi is None:
        return 5.0
    if 50 <= rsi <= 65:
        score = 9.0
    elif 40 <= rsi < 50 or 65 < rsi <= 75:
        score = 7.0
    else:
        score = 3.0
    if (t.get("macd_histogram") or 0) > 0:
        score += 1.0
    return min(10.0, score)


def _volume(t: dict[str, Any]) -> float:
    rv = t.get("rel_volume")
    if rv is None:
        return 5.0
    if rv >= 1.5:
        return 9.5
    if rv >= 1.0:
        return 7.0
    return 3.0


_SETUP_QUALITY = {"breakout": 8.0, "pullback": 7.0, "range": 4.0, "breakdown": 1.0}


def rules_breakdown(t: dict[str, Any]) -> dict[str, float]:
    """Return the four rubric sub-scores for a technical bundle."""
    return {
        "trend_alignment": _trend(t),
        "momentum": _momentum(t),
        "volume_confirmation": _volume(t),
        "setup_quality": _SETUP_QUALITY.get(t.get("setup_type") or "", 4.0),
    }


def rules_score(t: dict[str, Any]) -> Optional[float]:
    """
    Composite 0-10 score: mean of the four sub-scores, capped at 3.0 for
    breakdown setups (the rubric says to penalise those heavily).
    """
    if not t:
        return None
    b = rules_breakdown(t)
    score = sum(b.values()) / len(b)
    if t.get("setup_type") == "breakdown":
        score = min(score, 3.0)
    return round(score, 3)
