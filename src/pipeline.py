"""
src/pipeline.py
────────────────
Orchestrates a full run: ingest -> score -> exit-check -> report.
Used by both run.py (CLI) and dashboard.py (Streamlit UI) so the
orchestration logic lives in exactly one place.
"""

import logging
import sys
import time
from datetime import date
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import MAX_TICKERS_PER_RUN, WATCHLIST
from src.data.ingestion_pipeline import ingest_watchlist
from src.exits.exit_checker import check_all_open_positions
from src.reporting.excel_report import generate_report
from src.scoring.engine import score_ticker
from src.utils.database import log_run

logger = logging.getLogger(__name__)


def run_pipeline(tickers: Optional[list[str]] = None, as_of_date: Optional[date] = None) -> dict:
    """
    Run the full pipeline: ingest -> score (both streams) -> exit-check -> report.

    Parameters
    ----------
    tickers    : Tickers to ingest and score. Defaults to WATCHLIST, capped at
                 MAX_TICKERS_PER_RUN to control Claude API cost.
    as_of_date : Date to run as of. Defaults to today.

    Returns a summary dict: tickers_run, tickers_passed, claude_calls,
    claude_cost_usd, exits_triggered, report_path, errors.
    """
    start = time.time()
    as_of_date = as_of_date or date.today()
    run_date = as_of_date.isoformat()
    tickers = (tickers or WATCHLIST)[:MAX_TICKERS_PER_RUN]

    errors: list[str] = []
    tickers_passed = 0
    claude_calls = 0
    claude_cost_usd = 0.0

    logger.info("[pipeline] Ingesting %d tickers", len(tickers))
    bundles = ingest_watchlist(tickers, run_date=run_date)

    for bundle in bundles:
        ticker = bundle["ticker"]
        if bundle.get("errors"):
            errors.append(f"{ticker}: ingestion errors — {bundle['errors']}")
        try:
            result = score_ticker(ticker, "both", bundle, run_date=run_date)
        except Exception as exc:
            logger.error("[pipeline] %s: scoring failed (%s)", ticker, exc)
            errors.append(f"{ticker}: scoring failed — {exc}")
            continue

        for stream_result in result.values():
            claude_calls += len(stream_result.get("agent_outputs", {}))
            claude_cost_usd += stream_result.get("total_cost_usd") or 0.0
            if stream_result.get("passed_gate"):
                tickers_passed += 1

    logger.info("[pipeline] Checking open positions for exits")
    exit_results = check_all_open_positions(as_of_date=as_of_date)
    exits_triggered = sum(1 for r in exit_results if r.get("action") in ("exit", "partial_exit"))

    logger.info("[pipeline] Generating report")
    report_path = generate_report(as_of_date=as_of_date)

    duration_secs = round(time.time() - start, 2)
    status = "success" if not errors else ("partial" if tickers_passed or bundles else "failed")

    log_run(
        run_type="daily",
        status=status,
        tickers_run=len(tickers),
        tickers_passed=tickers_passed,
        claude_calls=claude_calls,
        claude_cost_usd=round(claude_cost_usd, 6),
        duration_secs=duration_secs,
        error_message="; ".join(errors) if errors else None,
    )

    return {
        "tickers_run": len(tickers),
        "tickers_passed": tickers_passed,
        "claude_calls": claude_calls,
        "claude_cost_usd": round(claude_cost_usd, 6),
        "exits_triggered": exits_triggered,
        "report_path": report_path,
        "errors": errors,
    }
