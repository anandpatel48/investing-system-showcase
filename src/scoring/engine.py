"""
src/scoring/engine.py
──────────────────────
Main scoring orchestrator for Phase 4.

Takes a data bundle from Phase 2 (ingest_ticker) and:
  1. Routes to position or swing stream (or both)
  2. Calls appropriate Claude agents (Phase 3)
  3. Computes numeric sub-scores (score_helpers)
  4. Applies risk filters
  5. Computes weighted composite score
  6. Checks gate threshold
  7. Persists to DB (scores table)
  8. Returns a structured ScoreResult dict

Usage
─────
    from src.data.ingestion_pipeline import ingest_ticker
    from src.scoring.engine import score_ticker

    bundle = ingest_ticker("NVDA")
    result = score_ticker("NVDA", "position", bundle)
"""

import logging
import sys
from datetime import date
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config.settings import (
    POSITION_WEIGHTS,
    SWING_WEIGHTS,
    POSITION_SCORE_GATE,
    SWING_SCORE_GATE,
)
from src.agents.fundamentals_agent import score_fundamentals
from src.agents.technical_agent    import score_technical
from src.agents.sentiment_agent    import score_sentiment
from src.agents.macro_agent        import score_macro
from src.scoring.score_helpers     import (
    compute_ownership_score,
    compute_volume_options_score,
    compute_catalyst_score,
)
from src.scoring.risk_filters      import apply_risk_filters
from src.utils.database            import insert_score

logger = logging.getLogger(__name__)

StreamType = Literal["position", "swing", "both"]


# ── Public API ─────────────────────────────────────────────────────────────

def score_ticker(
    ticker: str,
    stream: StreamType,
    bundle: dict,
    run_date: str | None = None,
    persist: bool = True,
) -> dict:
    """
    Score a ticker for the given stream(s).

    Parameters
    ----------
    ticker   : Stock symbol, e.g. 'NVDA'
    stream   : 'position', 'swing', or 'both'
    bundle   : Data bundle from ingest_ticker()
    run_date : ISO date string (defaults to today)
    persist  : Write result to the scores table (default True)

    Returns a dict with keys:
        ticker, stream, run_date, composite_score, passed_gate,
        sub_scores, agent_outputs, risk_filter_passed,
        risk_filter_reason, total_cost_usd, errors
    """
    run_date = run_date or date.today().isoformat()
    ticker   = ticker.upper()

    if stream == "both":
        pos  = score_ticker(ticker, "position", bundle, run_date, persist)
        swg  = score_ticker(ticker, "swing",    bundle, run_date, persist)
        return {"position": pos, "swing": swg}

    if stream == "position":
        return _score_position(ticker, bundle, run_date, persist)
    if stream == "swing":
        return _score_swing(ticker, bundle, run_date, persist)

    raise ValueError(f"Unknown stream: {stream!r}. Must be 'position', 'swing', or 'both'.")


# ── Position stream ────────────────────────────────────────────────────────

def _score_position(ticker: str, bundle: dict, run_date: str, persist: bool) -> dict:
    """Run the full position-stream scoring pipeline."""
    errors: list[str] = []
    agent_outputs: dict = {}
    total_cost = 0.0

    # ── Risk filter first ──────────────────────────────────────────────────
    risk_passed, risk_reason = apply_risk_filters(bundle)

    # ── Agent calls ────────────────────────────────────────────────────────
    fund_data = _build_fundamentals_input(bundle)
    fund_out  = score_fundamentals(ticker, fund_data)
    if fund_out is None:
        errors.append("fundamentals agent failed")
        fund_score = None
    else:
        fund_score = fund_out["score"]
        total_cost += fund_out.get("cost_usd", 0.0)
        agent_outputs["fundamentals"] = fund_out

    macro_data = _build_macro_input(ticker, bundle)
    macro_out  = score_macro(ticker, macro_data)
    if macro_out is None:
        errors.append("macro agent failed")
        macro_score = None
    else:
        macro_score = macro_out["score"]
        total_cost += macro_out.get("cost_usd", 0.0)
        agent_outputs["macro"] = macro_out

    sent_data = _build_sentiment_input(bundle)
    sent_out  = score_sentiment(ticker, sent_data)
    if sent_out is None:
        errors.append("sentiment agent failed")
        sent_score = None
    else:
        sent_score = sent_out["score"]
        total_cost += sent_out.get("cost_usd", 0.0)
        agent_outputs["sentiment"] = sent_out

    # ── Numeric sub-score ──────────────────────────────────────────────────
    ownership_score = compute_ownership_score(bundle.get("insider_summary") or {})

    # ── Composite ─────────────────────────────────────────────────────────
    sub_scores = {
        "fundamentals":  fund_score,
        "macro":         macro_score,
        "ownership":     ownership_score,
        "sentiment":     sent_score,
    }
    composite, gate_passed = _compute_position_composite(sub_scores, risk_passed)

    result = _build_result(
        ticker, "position", run_date, composite, gate_passed,
        sub_scores, agent_outputs, risk_passed, risk_reason,
        total_cost, errors,
    )

    if persist:
        _persist(result)

    return result


# ── Swing stream ───────────────────────────────────────────────────────────

def _score_swing(ticker: str, bundle: dict, run_date: str, persist: bool) -> dict:
    """Run the full swing-stream scoring pipeline."""
    errors: list[str] = []
    agent_outputs: dict = {}
    total_cost = 0.0

    # ── Risk filter first ──────────────────────────────────────────────────
    risk_passed, risk_reason = apply_risk_filters(bundle)

    # ── Agent calls ────────────────────────────────────────────────────────
    tech_out = score_technical(ticker, bundle.get("technicals") or {})
    if tech_out is None:
        errors.append("technical agent failed")
        tech_score = None
    else:
        tech_score = tech_out["score"]
        total_cost += tech_out.get("cost_usd", 0.0)
        agent_outputs["technical"] = tech_out

    sent_data = _build_sentiment_input(bundle)
    sent_out  = score_sentiment(ticker, sent_data)
    if sent_out is None:
        errors.append("sentiment agent failed")
        sent_score = None
    else:
        sent_score = sent_out["score"]
        total_cost += sent_out.get("cost_usd", 0.0)
        agent_outputs["sentiment"] = sent_out

    # ── Numeric sub-scores ─────────────────────────────────────────────────
    vol_opts_score = compute_volume_options_score(
        bundle.get("options_summary") or {},
        bundle.get("options_pcr") or {},
        bundle.get("technicals") or {},
    )
    catalyst_score = compute_catalyst_score(
        bundle.get("news") or [],
        bundle.get("options_summary") or {},
        bundle.get("social_summary") or {},
    )

    # ── Composite ─────────────────────────────────────────────────────────
    sub_scores = {
        "technical":      tech_score,
        "volume_options": vol_opts_score,
        "catalyst":       catalyst_score,
        "sentiment":      sent_score,
    }
    composite, gate_passed = _compute_swing_composite(sub_scores, risk_passed)

    result = _build_result(
        ticker, "swing", run_date, composite, gate_passed,
        sub_scores, agent_outputs, risk_passed, risk_reason,
        total_cost, errors,
    )

    if persist:
        _persist(result)

    return result


# ── Composite math ─────────────────────────────────────────────────────────

def _compute_position_composite(
    sub_scores: dict, risk_passed: bool
) -> tuple[float | None, bool]:
    """
    Weighted composite for position stream.
    Returns (composite_score, passed_gate).
    If any Claude agent failed, composite reflects available scores with renormalised weights.
    """
    weights = {
        "fundamentals": POSITION_WEIGHTS["fundamentals"],
        "macro":        POSITION_WEIGHTS["macro_sector"],
        "ownership":    POSITION_WEIGHTS["inst_ownership"],
        "sentiment":    POSITION_WEIGHTS["sentiment"],
    }
    return _weighted_composite(sub_scores, weights, POSITION_SCORE_GATE, risk_passed)


def _compute_swing_composite(
    sub_scores: dict, risk_passed: bool
) -> tuple[float | None, bool]:
    """
    Weighted composite for swing stream.
    volume_options and catalyst are numeric (never None), so weight renormalisation
    only applies when Claude agents (technical, sentiment) fail.
    """
    weights = {
        "technical":      SWING_WEIGHTS["technical"],
        "volume_options": SWING_WEIGHTS["volume_options"],
        "catalyst":       SWING_WEIGHTS["catalyst"],
        "sentiment":      SWING_WEIGHTS["sentiment"],
    }
    return _weighted_composite(sub_scores, weights, SWING_SCORE_GATE, risk_passed)


def _weighted_composite(
    sub_scores: dict,
    weights: dict,
    gate: float,
    risk_passed: bool,
) -> tuple[float | None, bool]:
    """
    Compute a weighted composite from sub_scores and weights.
    Skips None sub-scores and renormalises remaining weights.
    Returns (composite, passed_gate).
    """
    total_w = 0.0
    total_s = 0.0
    for key, score in sub_scores.items():
        if score is None:
            continue
        w = weights.get(key, 0.0)
        total_w += w
        total_s += score * w

    if total_w == 0.0:
        logger.error("[engine] no valid sub-scores — composite is None")
        return None, False

    composite = round(total_s / total_w, 3)
    passed    = risk_passed and (composite >= gate)
    return composite, passed


# ── Input builders ─────────────────────────────────────────────────────────

def _build_fundamentals_input(bundle: dict) -> dict:
    """Extract the most relevant fundamentals data for the agent (token-efficient)."""
    fund = bundle.get("fundamentals") or {}
    quarter_fields = ("date", "filingDate", "revenue", "grossProfit", "operatingIncome", "netIncome", "eps")
    bal_fields = ("date", "cashAndShortTermInvestments", "totalDebt", "netDebt", "totalStockholdersEquity")
    bal = (fund.get("balance") or fund.get("balance_sheet") or [{}])[0] or {}
    return {
        # Units: *_pct fields are percentages (23.4 = 23.4%); money in reporting currency
        "summary":        bundle.get("fundamental_summary") or {},
        "quarters":       [{k: q.get(k) for k in quarter_fields if k in q}
                           for q in (fund.get("income") or [])[:5]],
        "balance_sheet":  {k: bal.get(k) for k in bal_fields if k in bal},
    }


def _build_sentiment_input(bundle: dict) -> dict:
    """Extract sentiment inputs; cap list sizes to save tokens."""
    return {
        "social_summary":   bundle.get("social_summary") or {},
        "social_posts":     [
            {k: m.get(k) for k in ("created_at", "sentiment", "likes", "user_followers", "body")}
            for m in (bundle.get("social") or [])[:15]
        ],
        "news":             (bundle.get("news") or [])[:5],
    }


def _build_macro_input(ticker: str, bundle: dict) -> dict:
    """Build macro agent input from available data."""
    tech = bundle.get("technicals") or {}
    return {
        "ticker":             ticker,
        "insider_summary":    bundle.get("insider_summary") or {},
        "technicals":         {
            "price_vs_20ema":  tech.get("price_vs_20ema"),
            "price_vs_200ema": tech.get("price_vs_200ema"),
            "setup_type":      tech.get("setup_type"),
            "rel_volume":      tech.get("rel_volume"),
        },
        "fundamental_summary": bundle.get("fundamental_summary") or {},
        "note": (
            "Sector ETF data not yet available in this pipeline version. "
            "Score macro/sector based on available fundamental and technical context."
        ),
    }


# ── Helpers ────────────────────────────────────────────────────────────────

def _build_result(
    ticker: str,
    stream: str,
    run_date: str,
    composite: float | None,
    gate_passed: bool,
    sub_scores: dict,
    agent_outputs: dict,
    risk_filter_passed: bool,
    risk_filter_reason: str | None,
    total_cost_usd: float,
    errors: list[str],
) -> dict:
    return {
        "ticker":             ticker,
        "stream":             stream,
        "run_date":           run_date,
        "composite_score":    composite,
        "passed_gate":        gate_passed,
        "sub_scores":         sub_scores,
        "agent_outputs":      agent_outputs,
        "risk_filter_passed": risk_filter_passed,
        "risk_filter_reason": risk_filter_reason,
        "total_cost_usd":     round(total_cost_usd, 6),
        "errors":             errors,
    }


def _persist(result: dict) -> None:
    """Write a score result to the scores table. Logs but never raises."""
    try:
        ticker = result["ticker"]
        ss     = result["sub_scores"]
        ao     = result["agent_outputs"]

        raw_outputs = {
            "fundamentals": _json_raw(ao.get("fundamentals")),
            "technical":    _json_raw(ao.get("technical")),
            "sentiment":    _json_raw(ao.get("sentiment")),
            "macro":        _json_raw(ao.get("macro")),
        }

        # Map to DB column names (sub_scores uses stream-agnostic keys)
        db_sub_scores = {
            "fundamentals":  ss.get("fundamentals"),
            "macro":         ss.get("macro"),
            "ownership":     ss.get("ownership"),
            "technical":     ss.get("technical"),
            "volume_options": ss.get("volume_options"),
            "catalyst":      ss.get("catalyst"),
            "sentiment":     ss.get("sentiment"),
        }

        insert_score(
            ticker=ticker,
            stream=result["stream"],
            run_date=result["run_date"],
            composite_score=result["composite_score"] or 0.0,
            passed_gate=result["passed_gate"],
            sub_scores=db_sub_scores,
            raw_outputs=raw_outputs,
            claude_cost_usd=result["total_cost_usd"],
            risk_filter_passed=result["risk_filter_passed"],
            risk_filter_reason=result["risk_filter_reason"],
        )
        logger.info(
            "[engine] %s (%s) persisted — score=%.2f passed=%s",
            ticker, result["stream"],
            result["composite_score"] or 0.0,
            result["passed_gate"],
        )
    except Exception as exc:
        logger.error("[engine] DB persist failed for %s: %s", result.get("ticker"), exc)


def _json_raw(agent_output: dict | None) -> str | None:
    """Serialise agent output to a JSON string for DB storage, or return None."""
    if agent_output is None:
        return None
    import json
    try:
        # Store everything except cost_usd (that's on the parent record)
        payload = {k: v for k, v in agent_output.items() if k != "cost_usd"}
        return json.dumps(payload)
    except Exception:
        return None
