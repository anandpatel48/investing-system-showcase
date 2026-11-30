"""
src/exits/exit_checker.py
────────────────────────────
Main exit-tracking orchestrator for Phase 5.

For every open position:
  1. Fetch a current quote (and, for swing plays, days-to-earnings)
  2. Run hard exit rules (stop loss, earnings buffer, targets, trailing
     stop, time stop) via exit_rules.py
  3. On the rescore cadence, run soft checks (thesis decay, full rescore)
  4. Execute any resulting full/partial exit against the database

Usage
─────
    from src.exits.exit_checker import check_all_open_positions

    results = check_all_open_positions()
"""

import json
import logging
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config.settings import (
    POSITION_PARTIAL_SELL_FRAC,
    POSITION_RESCORE_INTERVAL,
    POSITION_MIN_SCORE_HOLD,
    SWING_RESCORE_INTERVAL_DAYS,
    SWING_MIN_SCORE_HOLD,
    OUTCOME_BREAKEVEN_THRESHOLD_PCT,
)
from src.exits.exit_rules import (
    check_stop_loss,
    check_time_stop,
    check_targets,
    check_trailing_stop,
    check_earnings_buffer,
)
from src.agents.thesis_decay_agent import check_thesis_decay
from src.data.price_collector import get_current_quote
from src.data.earnings_collector import get_days_to_earnings
from src.data.ingestion_pipeline import ingest_ticker
from src.scoring.engine import score_ticker
from src.utils.database import (
    get_open_positions,
    update_position,
    close_position,
    insert_trade,
    insert_outcome,
    log_exit_trigger,
    get_shares_sold,
    log_run,
)

logger = logging.getLogger(__name__)


def _parse_date(value: str) -> date:
    return datetime.fromisoformat(value).date()


# ── Public API ─────────────────────────────────────────────────────────────

def check_all_open_positions(stream: str = None, as_of_date: date = None) -> list[dict]:
    """
    Run exit checks against every open position (optionally filtered by stream).
    Fetches fresh price data per ticker, executes any exits that fire, and
    logs a system_log entry for the run.

    Returns a list of per-position summary dicts.
    """
    as_of_date = as_of_date or date.today()
    positions = get_open_positions(stream)
    results = []
    tickers_run = 0
    tickers_exited = 0

    for position in positions:
        ticker = position["ticker"]
        tickers_run += 1

        try:
            quote = get_current_quote(ticker)
        except Exception as exc:
            logger.error("[exit] %s: quote fetch failed: %s", ticker, exc)
            results.append({
                "position_id": position["id"], "ticker": ticker,
                "action": "skipped", "detail": f"quote error: {exc}",
            })
            continue

        days_to_earnings = None
        if position["stream"] == "swing":
            try:
                days_to_earnings = get_days_to_earnings(ticker)
            except Exception as exc:
                logger.warning("[exit] %s: earnings lookup failed: %s", ticker, exc)

        bundle = None
        if _rescore_due(position, as_of_date):
            try:
                bundle = ingest_ticker(ticker, run_date=as_of_date.isoformat(), store_signals=False)
            except Exception as exc:
                logger.error("[exit] %s: bundle ingest failed: %s", ticker, exc)

        result = check_position(position, quote, days_to_earnings, bundle, as_of_date)
        if result["action"] == "exit":
            tickers_exited += 1
        results.append(result)

    status = "partial" if any(r["action"] == "skipped" for r in results) else "success"
    log_run(run_type="exit_check", status=status,
             tickers_run=tickers_run, tickers_passed=tickers_exited)

    return results


def check_position(
    position,
    price_quote: dict,
    days_to_earnings: Optional[int] = None,
    bundle: Optional[dict] = None,
    as_of_date: Optional[date] = None,
) -> dict:
    """
    Run all exit checks for a single open position and execute any exit that
    fires. Returns a summary dict: {position_id, ticker, action, detail}.
    action is one of: 'hold', 'exit', 'partial_exit', 'skipped'.
    """
    as_of_date = as_of_date or date.today()
    ticker = position["ticker"]
    current_price = price_quote.get("price") if price_quote else None
    summary = {"position_id": position["id"], "ticker": ticker, "action": "hold", "detail": None}

    if current_price is None:
        logger.warning("[exit] %s: no current price available — skipping", ticker)
        summary["action"] = "skipped"
        summary["detail"] = "no price data"
        return summary

    # ── 1. Stop loss ────────────────────────────────────────────────────────
    if check_stop_loss(position, current_price):
        _log_trigger(position, "hard", "stop_loss", "full_exit", current_price,
                     f"price {current_price} <= stop {position['stop_loss']}")
        _execute_full_exit(position, current_price, as_of_date, "stop")
        summary["action"], summary["detail"] = "exit", "stop_loss"
        return summary

    # ── 2. Earnings buffer (swing only) ───────────────────────────────────
    if check_earnings_buffer(position, days_to_earnings):
        _log_trigger(position, "hard", "earnings_buffer", "full_exit", current_price,
                     f"earnings in {days_to_earnings} day(s)")
        _execute_full_exit(position, current_price, as_of_date, "earnings_buffer")
        summary["action"], summary["detail"] = "exit", "earnings_buffer"
        return summary

    # ── 3. Targets (position stream only) ─────────────────────────────────
    target_hits = check_targets(position, current_price)
    for target_name in target_hits:
        _log_trigger(position, "soft", target_name, "partial_exit", current_price,
                     f"price {current_price} hit {target_name} ({position[target_name]})")
        _execute_partial_exit(position, current_price, as_of_date, target_name)
        summary["action"], summary["detail"] = "partial_exit", target_name

    # ── 4. Trailing stop (swing only) ─────────────────────────────────────
    if position["stream"] == "swing":
        triggered, new_hwm, trailing_level = check_trailing_stop(position, current_price)
        if new_hwm != position["high_water_mark"] or trailing_level != position["trailing_stop"]:
            update_position(position["id"], high_water_mark=new_hwm, trailing_stop=trailing_level)
        if triggered:
            _log_trigger(position, "hard", "trailing_stop", "full_exit", current_price,
                         f"price {current_price} <= trailing stop {trailing_level}")
            _execute_full_exit(position, current_price, as_of_date, "trailing_stop")
            summary["action"], summary["detail"] = "exit", "trailing_stop"
            return summary

    # ── 5. Time stop ───────────────────────────────────────────────────────
    if check_time_stop(position, as_of_date):
        _log_trigger(position, "hard", "time_stop", "full_exit", current_price,
                     f"held past time stop as of {as_of_date.isoformat()}")
        _execute_full_exit(position, current_price, as_of_date, "time")
        summary["action"], summary["detail"] = "exit", "time_stop"
        return summary

    # ── 6/7. Soft checks — thesis decay + periodic rescore ─────────────────
    if bundle is not None and _rescore_due(position, as_of_date):
        thesis_result = _check_thesis(position, current_price, bundle, as_of_date)
        if thesis_result is not None:
            rec = thesis_result["recommendation"]
            if rec == "exit":
                _log_trigger(position, "thesis_decay", "thesis_broken", "full_exit", current_price,
                             thesis_result.get("rationale"))
                _execute_full_exit(position, current_price, as_of_date, "thesis",
                                    thesis_was_correct=False,
                                    thesis_invalidation=thesis_result.get("rationale"))
                summary["action"], summary["detail"] = "exit", "thesis_decay"
                return summary

            action_taken = "alert_sent" if rec == "monitor" else "hold"
            _log_trigger(position, "thesis_decay", f"thesis_{rec}", action_taken, current_price,
                         thesis_result.get("rationale"))
            update_position(position["id"], thesis_intact=int(thesis_result["thesis_intact"]))

        score_result = score_ticker(ticker, position["stream"], bundle,
                                     run_date=as_of_date.isoformat())
        composite = score_result.get("composite_score")
        min_hold = POSITION_MIN_SCORE_HOLD if position["stream"] == "position" else SWING_MIN_SCORE_HOLD
        if composite is not None and composite < min_hold:
            _log_trigger(position, "soft", "score_drop", "full_exit", current_price,
                         f"rescore {composite} < min hold {min_hold}")
            _execute_full_exit(position, current_price, as_of_date, "score_drop")
            summary["action"], summary["detail"] = "exit", "score_drop"
            return summary

    return summary


# ── Rescore cadence ──────────────────────────────────────────────────────────

def _rescore_due(position, as_of_date: date) -> bool:
    """True if enough days have elapsed since entry to trigger a periodic soft check."""
    entry_date = _parse_date(position["entry_date"])
    days_held = (as_of_date - entry_date).days
    if days_held <= 0:
        return False
    interval = POSITION_RESCORE_INTERVAL if position["stream"] == "position" else SWING_RESCORE_INTERVAL_DAYS
    return days_held % interval == 0


def _check_thesis(position, current_price: float, bundle: dict, as_of_date: date) -> Optional[dict]:
    entry_date = _parse_date(position["entry_date"])
    days_held = (as_of_date - entry_date).days
    current_data = {
        "technicals": bundle.get("technicals"),
        "fundamental_summary": bundle.get("fundamental_summary"),
        "news": (bundle.get("news") or [])[:5],
        "signals": bundle.get("signals"),
    }
    return check_thesis_decay(
        ticker=position["ticker"],
        thesis=position["thesis"] or "",
        entry_date=position["entry_date"],
        days_held=days_held,
        entry_price=position["entry_price"],
        current_price=current_price,
        current_data=current_data,
    )


# ── Exit execution ────────────────────────────────────────────────────────────

def _remaining_shares(position) -> Optional[float]:
    """Shares still held, or None if the position was never opened with a share count."""
    if position["shares"] is None:
        return None
    sold = get_shares_sold(position["id"])
    return round(position["shares"] - sold, 4)


def _execute_full_exit(
    position,
    exit_price: float,
    exit_date: date,
    exit_reason: str,
    thesis_was_correct: Optional[bool] = None,
    thesis_invalidation: Optional[str] = None,
) -> None:
    """Close a position, record the closing trade, and write the outcome row."""
    position_id = position["id"]
    ticker = position["ticker"]
    entry_price = position["entry_price"]
    entry_date = _parse_date(position["entry_date"])
    exit_date_str = exit_date.isoformat()

    pnl_pct = (exit_price - entry_price) / entry_price
    initial_risk_pct = abs(entry_price - position["stop_loss"]) / entry_price
    r_multiple = round(pnl_pct / initial_risk_pct, 3) if initial_risk_pct else None
    hold_days = (exit_date - entry_date).days

    remaining_shares = _remaining_shares(position)
    pnl_dollars = round(remaining_shares * (exit_price - entry_price), 2) if remaining_shares is not None else None

    close_position(position_id, exit_date_str, exit_price, exit_reason)

    insert_trade(
        position_id=position_id, ticker=ticker, action="sell",
        trade_date=exit_date_str, price=exit_price,
        shares=remaining_shares, pnl_pct=round(pnl_pct * 100, 3),
        pnl_dollars=pnl_dollars, r_multiple=r_multiple,
        notes=f"exit_reason={exit_reason}",
    )

    if abs(pnl_pct) < OUTCOME_BREAKEVEN_THRESHOLD_PCT:
        outcome = "breakeven"
    else:
        outcome = "win" if pnl_pct > 0 else "loss"

    entry_scores = {}
    if position["entry_score_detail"]:
        try:
            entry_scores = json.loads(position["entry_score_detail"])
        except (TypeError, ValueError):
            entry_scores = {}
    entry_scores.setdefault("composite", position["entry_score"])

    insert_outcome(
        position_id=position_id, ticker=ticker, stream=position["stream"],
        outcome=outcome, pnl_pct=pnl_pct * 100, exit_reason=exit_reason,
        r_multiple=r_multiple, hold_days=hold_days, entry_scores=entry_scores,
        thesis_was_correct=thesis_was_correct, thesis_invalidation=thesis_invalidation,
    )


def _execute_partial_exit(position, current_price: float, exit_date: date, target_name: str) -> None:
    """Trim a position at a profit target. Sells POSITION_PARTIAL_SELL_FRAC of entry shares
    when shares are known; otherwise logs a percentage-only trim (no share/dollar math)."""
    position_id = position["id"]
    ticker = position["ticker"]
    entry_price = position["entry_price"]
    pnl_pct = (current_price - entry_price) / entry_price * 100

    sell_shares = None
    pnl_dollars = None
    if position["shares"] is not None:
        remaining = _remaining_shares(position)
        sell_shares = round(min(remaining, position["shares"] * POSITION_PARTIAL_SELL_FRAC), 4)
        pnl_dollars = round(sell_shares * (current_price - entry_price), 2)

    insert_trade(
        position_id=position_id, ticker=ticker, action="partial_sell",
        trade_date=exit_date.isoformat(), price=current_price,
        shares=sell_shares, pnl_pct=round(pnl_pct, 3), pnl_dollars=pnl_dollars,
        notes=f"target={target_name}",
    )
    update_position(position_id, status="partial")


def _log_trigger(position, trigger_type: str, trigger_name: str, action_taken: str,
                  price: Optional[float], detail: Optional[str]) -> None:
    log_exit_trigger(
        position_id=position["id"], ticker=position["ticker"],
        trigger_type=trigger_type, trigger_name=trigger_name,
        action_taken=action_taken, price_at_trigger=price, detail=detail,
    )
