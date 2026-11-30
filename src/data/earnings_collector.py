"""
src/data/earnings_collector.py
────────────────────────────────
Fetches the next earnings date via yfinance.
Falls back to synthetic deterministic data if yfinance fails or is unavailable,
matching the pattern used in price_collector.py.
"""

import hashlib
import logging
from datetime import date, datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)


# ── Mock helpers ───────────────────────────────────────────────────────────

def _mock_seed(ticker: str) -> float:
    """Deterministic seed from ticker string so mocks are repeatable."""
    return (int(hashlib.md5(ticker.encode()).hexdigest(), 16) % 10000) / 100.0


def _mock_earnings_date(ticker: str, as_of: date) -> str:
    """Return a deterministic upcoming earnings date seeded by ticker name."""
    seed = _mock_seed(ticker)
    days_out = int(seed) % 60  # 0-59 days out, deterministic per ticker
    return (as_of + timedelta(days=days_out)).isoformat()


# ── Live fetcher ───────────────────────────────────────────────────────────

def get_next_earnings_date(ticker: str) -> Optional[str]:
    """
    Fetch the next upcoming earnings date for *ticker* as an ISO date string.

    Tries yfinance's earnings calendar first. Falls back to a deterministic
    mock date on any error or missing dependency so downstream logic and
    tests stay reproducible without live API access.
    """
    try:
        import yfinance as yf
        tk = yf.Ticker(ticker)
        edates = tk.get_earnings_dates(limit=8)
        if edates is None or edates.empty:
            raise ValueError("No earnings dates returned by yfinance")

        today = datetime.today()
        upcoming = [idx for idx in edates.index if idx.to_pydatetime().replace(tzinfo=None) >= today]
        if not upcoming:
            raise ValueError("No upcoming earnings dates found")

        next_date = min(upcoming).date().isoformat()
        logger.debug("[earnings] %s: next earnings %s from yfinance", ticker, next_date)
        return next_date
    except Exception as exc:
        logger.warning("[earnings] %s: yfinance failed (%s) — using mock", ticker, exc)
        return _mock_earnings_date(ticker, date.today())


def get_days_to_earnings(ticker: str, as_of: Optional[date] = None) -> Optional[int]:
    """
    Return the number of calendar days between *as_of* (default today) and
    *ticker*'s next earnings date. Returns None if the date can't be determined.
    """
    as_of = as_of or date.today()
    next_date = get_next_earnings_date(ticker)
    if not next_date:
        return None
    try:
        earnings_date = datetime.fromisoformat(next_date).date()
        return (earnings_date - as_of).days
    except (ValueError, TypeError) as exc:
        logger.warning("[earnings] %s: could not parse earnings date %r (%s)", ticker, next_date, exc)
        return None
