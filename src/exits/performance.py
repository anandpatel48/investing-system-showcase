"""
src/exits/performance.py
────────────────────────────
Lightweight performance reporting built on top of the outcomes/weight_history
tables. Reuses the DB query helpers rather than reimplementing SQL here.
"""

import logging
import sys
from datetime import date
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config.settings import (
    ATTRIBUTION_LOOKBACK_DAYS,
    WEIGHT_RECAL_INTERVAL_DAYS,
    EXPECTANCY_MIN_TRADES,
)
from src.utils.database import (
    get_win_rate,
    get_expectancy,
    get_signal_attribution,
    get_latest_weight_change,
)

logger = logging.getLogger(__name__)


def get_performance_summary(stream: str = None, lookback_days: int = 90) -> dict:
    """
    Combine win-rate stats and expectancy into a single summary dict.

    Returns keys: win, loss, breakeven, total, win_rate, avg_win_pnl,
    avg_loss_pnl, expectancy (None until EXPECTANCY_MIN_TRADES trades exist).
    """
    summary = get_win_rate(stream, lookback_days)
    summary["expectancy"] = get_expectancy(stream, lookback_days)
    summary["expectancy_min_trades"] = EXPECTANCY_MIN_TRADES
    return summary


def get_attribution_report(stream: str = None, lookback_days: int = ATTRIBUTION_LOOKBACK_DAYS) -> dict:
    """
    Average entry sub-scores split by outcome (win/loss/breakeven) over the
    lookback window, to see which signals correlate with wins.
    """
    return get_signal_attribution(stream, lookback_days)


def is_weight_recalibration_due(stream: str, as_of_date: Optional[date] = None) -> bool:
    """
    True if WEIGHT_RECAL_INTERVAL_DAYS have elapsed since the last weight
    change for *stream* (or if weights have never been recalibrated).

    This only flags that a review is due — it does not compute or apply new
    weights, which is a human judgment call.
    """
    as_of_date = as_of_date or date.today()
    last_change = get_latest_weight_change(stream)
    if last_change is None:
        return True

    effective_date = date.fromisoformat(last_change["effective_date"])
    days_since = (as_of_date - effective_date).days
    return days_since >= WEIGHT_RECAL_INTERVAL_DAYS
