"""
src/scoring/risk_filters.py
────────────────────────────
Hard risk filters applied after scoring.
A ticker that fails any filter is blocked from generating a trade signal,
regardless of its composite score.

Filters (applied in order):
  1. Minimum average daily volume  (liquidity)
  2. Maximum short interest        (squeeze / borrow risk)
  3. Earnings proximity            (binary event risk)
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config.settings import (
    MIN_AVG_DAILY_VOLUME,
    MAX_SHORT_INTEREST_PCT,
    EARNINGS_PROXIMITY_DAYS,
)

logger = logging.getLogger(__name__)


def apply_risk_filters(bundle: dict) -> tuple[bool, str | None]:
    """
    Run all risk filters against a data bundle.

    Parameters
    ----------
    bundle : The dict returned by ingest_ticker()

    Returns
    -------
    (passed, reason)
        passed = True means the ticker clears all filters.
        reason is a human-readable string explaining the first failure,
        or None if all filters passed.
    """
    ticker = bundle.get("ticker", "?")

    # ── 1. Liquidity filter ────────────────────────────────────────────────
    quote       = bundle.get("quote") or {}
    avg_vol_20d = quote.get("avg_volume_20d")

    if avg_vol_20d is not None:
        if avg_vol_20d < MIN_AVG_DAILY_VOLUME:
            reason = (
                f"avg 20d volume {avg_vol_20d:,} < minimum {MIN_AVG_DAILY_VOLUME:,} "
                f"(illiquid)"
            )
            logger.info("[risk] %s BLOCKED — %s", ticker, reason)
            return False, reason
    else:
        logger.debug("[risk] %s: avg_volume_20d not available — skipping liquidity check", ticker)

    # ── 2. Short interest filter ───────────────────────────────────────────
    signals          = bundle.get("signals") or {}
    short_interest   = signals.get("short_interest_pct")

    if short_interest is not None:
        if short_interest > MAX_SHORT_INTEREST_PCT:
            reason = (
                f"short interest {short_interest:.1%} > max {MAX_SHORT_INTEREST_PCT:.0%} "
                f"(squeeze / borrow risk)"
            )
            logger.info("[risk] %s BLOCKED — %s", ticker, reason)
            return False, reason
    else:
        logger.debug("[risk] %s: short_interest_pct not available — skipping", ticker)

    # ── 3. Earnings proximity filter ───────────────────────────────────────
    days_to_earnings = signals.get("days_to_earnings")

    if days_to_earnings is not None:
        if 0 <= days_to_earnings <= EARNINGS_PROXIMITY_DAYS:
            reason = (
                f"earnings in {days_to_earnings} day(s) — within {EARNINGS_PROXIMITY_DAYS}-day "
                f"buffer (binary event risk)"
            )
            logger.info("[risk] %s BLOCKED — %s", ticker, reason)
            return False, reason

    logger.debug("[risk] %s: all filters passed", ticker)
    return True, None


def is_swing_earnings_safe(signals: dict, buffer_days: int = 2) -> bool:
    """
    Check whether it is safe to enter a swing trade given earnings proximity.
    Swing plays exit 2 days before earnings by default.

    Returns True if safe to enter (earnings not imminent).
    """
    days = signals.get("days_to_earnings")
    if days is None:
        return True   # unknown — allow, but note the uncertainty
    return days > buffer_days
