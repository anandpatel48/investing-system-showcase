"""
src/exits/exit_rules.py
─────────────────────────
Pure exit-condition checks. Each function takes a position row (dict-like,
e.g. sqlite3.Row) plus current market data and returns a plain value —
no DB writes happen here. Mirrors the style of scoring/risk_filters.py.
"""

import logging
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config.settings import (
    POSITION_TIME_STOP_DAYS,
    SWING_TIME_STOP_DAYS,
    SWING_TRAILING_STOP_TRIGGER,
    SWING_TRAILING_STOP_PCT,
    SWING_EARNINGS_BUFFER_DAYS,
)

logger = logging.getLogger(__name__)


def _parse_date(value: str) -> date:
    return datetime.fromisoformat(value).date()


def check_stop_loss(position, current_price: float) -> bool:
    """True if current_price has hit or breached the position's stop loss."""
    stop_loss = position["stop_loss"]
    if stop_loss is None or current_price is None:
        return False
    return current_price <= stop_loss


def check_time_stop(position, as_of_date: date = None) -> bool:
    """
    True if the position has been held past its time-stop window.
    Position stream uses calendar days; swing stream uses trading days.
    """
    as_of_date = as_of_date or date.today()
    entry_date = _parse_date(position["entry_date"])

    if position["stream"] == "position":
        days_held = (as_of_date - entry_date).days
        return days_held >= POSITION_TIME_STOP_DAYS

    # swing — trading days only (numpy excludes the end date, so this counts
    # full trading days elapsed since entry)
    trading_days_held = int(np.busday_count(entry_date, as_of_date))
    return trading_days_held >= SWING_TIME_STOP_DAYS


def check_targets(position, current_price: float) -> list[str]:
    """Return which profit targets ('target_1', 'target_2') have been hit. Position stream only."""
    if position["stream"] != "position" or current_price is None:
        return []
    hits = []
    if position["target_1"] is not None and current_price >= position["target_1"]:
        hits.append("target_1")
    if position["target_2"] is not None and current_price >= position["target_2"]:
        hits.append("target_2")
    return hits


def check_trailing_stop(position, current_price: float) -> tuple[bool, float, float | None]:
    """
    Swing-only. Tracks the high-water mark and, once unrealized gain reaches
    SWING_TRAILING_STOP_TRIGGER, activates a trailing stop SWING_TRAILING_STOP_PCT
    below the high-water mark.

    Returns (triggered, new_high_water_mark, trailing_stop_level).
    trailing_stop_level is None until the trigger threshold has been reached.
    """
    entry_price = position["entry_price"]
    current_hwm = position["high_water_mark"] or entry_price
    new_hwm = max(current_hwm, current_price) if current_price is not None else current_hwm

    gain_from_entry = (new_hwm - entry_price) / entry_price
    if gain_from_entry < SWING_TRAILING_STOP_TRIGGER:
        return False, new_hwm, None

    trailing_stop_level = round(new_hwm * (1 - SWING_TRAILING_STOP_PCT), 4)
    triggered = current_price is not None and current_price <= trailing_stop_level
    return triggered, new_hwm, trailing_stop_level


def check_earnings_buffer(position, days_to_earnings: int | None) -> bool:
    """
    Swing-only. True if earnings fall within SWING_EARNINGS_BUFFER_DAYS,
    meaning the position should be exited ahead of the binary event.
    Unknown earnings dates (None) are treated as safe — no forced exit.
    """
    if position["stream"] != "swing" or days_to_earnings is None:
        return False
    return 0 <= days_to_earnings <= SWING_EARNINGS_BUFFER_DAYS
