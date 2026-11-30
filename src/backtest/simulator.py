"""
src/backtest/simulator.py
──────────────────────────
Simulates one swing trade on daily OHLC bars using the live exit rules
from config/settings.py (stop loss, profit target, trailing stop, time stop).

Conventions — chosen to be conservative, never flattering:
  - Signal on day D's close; entry at day D+1's open (no same-bar fills).
  - A gap through a level fills at the open, not at the level.
  - If a bar's range touches both the stop and the target, the stop wins
    (daily bars cannot tell us which came first).
  - The trailing stop for a bar uses the high-water mark from *prior* bars,
    so a bar cannot ratchet its own stop up and then trigger it.
  - Round-trip cost of SLIPPAGE_BPS per side is deducted from every trade.
  - The earnings-buffer rule is not simulated (no free point-in-time
    earnings calendar) — documented as a limitation.
"""

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.settings import (
    POSITION_PARTIAL_SELL_FRAC,
    POSITION_STOP_LOSS_PCT,
    POSITION_TARGET_1_PCT,
    POSITION_TARGET_2_PCT,
    POSITION_TIME_STOP_DAYS,
    SWING_STOP_LOSS_PCT,
    SWING_TARGET_PCT,
    SWING_TIME_STOP_DAYS,
    SWING_TRAILING_STOP_PCT,
    SWING_TRAILING_STOP_TRIGGER,
)

SLIPPAGE_BPS = 5.0


@dataclass
class TradeResult:
    """Outcome of one simulated trade."""
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    return_pct: float          # net of slippage, as a fraction (0.05 = +5%)
    exit_reason: str           # stop_loss | target | trailing_stop | time_stop | end_of_data
    bars_held: int

    def to_dict(self) -> dict:
        return asdict(self)


def simulate_swing_trade(
    history: pd.DataFrame,
    signal_idx: int,
    stop_pct: float = SWING_STOP_LOSS_PCT,
    target_pct: float = SWING_TARGET_PCT,
    time_stop_bars: int = SWING_TIME_STOP_DAYS,
    trail_trigger: float = SWING_TRAILING_STOP_TRIGGER,
    trail_pct: float = SWING_TRAILING_STOP_PCT,
    slippage_bps: float = SLIPPAGE_BPS,
) -> Optional[TradeResult]:
    """
    Simulate a long entry the bar after `signal_idx`.

    Returns None when there is no next bar to enter on. If data ends before
    any exit triggers, the trade is marked to the last close ('end_of_data').
    """
    entry_idx = signal_idx + 1
    if entry_idx >= len(history):
        return None

    opens, highs, lows, closes = (history[c].to_numpy() for c in ("Open", "High", "Low", "Close"))
    dates = history.index
    entry = float(opens[entry_idx])
    stop = entry * (1 - stop_pct)
    target = entry * (1 + target_pct)
    hwm = entry

    exit_price, reason, exit_idx = None, None, None
    last_idx = min(entry_idx + time_stop_bars - 1, len(history) - 1)

    for i in range(entry_idx, last_idx + 1):
        o, h, l, c = float(opens[i]), float(highs[i]), float(lows[i]), float(closes[i])

        trail_level = hwm * (1 - trail_pct) if (hwm - entry) / entry >= trail_trigger else None
        effective_stop = max(stop, trail_level) if trail_level else stop
        stop_reason = "trailing_stop" if trail_level and trail_level > stop else "stop_loss"

        # Gap at the open (skip on the entry bar — we bought at that open)
        if i > entry_idx and o <= effective_stop:
            exit_price, reason, exit_idx = o, stop_reason, i
            break
        if i > entry_idx and o >= target:
            exit_price, reason, exit_idx = o, "target", i
            break
        # Intrabar: stop checked before target (conservative)
        if l <= effective_stop:
            exit_price, reason, exit_idx = effective_stop, stop_reason, i
            break
        if h >= target:
            exit_price, reason, exit_idx = target, "target", i
            break

        hwm = max(hwm, h)

    if exit_price is None:
        exit_idx = last_idx
        exit_price = float(closes[last_idx])
        bars = last_idx - entry_idx + 1
        reason = "time_stop" if bars >= time_stop_bars else "end_of_data"

    gross = exit_price / entry - 1
    net = gross - 2 * slippage_bps / 10_000
    return TradeResult(
        entry_date=dates[entry_idx].date().isoformat(),
        exit_date=dates[exit_idx].date().isoformat(),
        entry_price=round(entry, 4),
        exit_price=round(float(exit_price), 4),
        return_pct=round(net, 6),
        exit_reason=reason,
        bars_held=exit_idx - entry_idx + 1,
    )


def simulate_position_trade(
    history: pd.DataFrame,
    signal_idx: int,
    stop_pct: float = POSITION_STOP_LOSS_PCT,
    target_1_pct: float = POSITION_TARGET_1_PCT,
    target_2_pct: float = POSITION_TARGET_2_PCT,
    partial_frac: float = POSITION_PARTIAL_SELL_FRAC,
    time_stop_days: int = POSITION_TIME_STOP_DAYS,
    slippage_bps: float = SLIPPAGE_BPS,
) -> Optional[TradeResult]:
    """
    Simulate a position-stream trade with the live rules: fixed stop below
    entry, partial sales (partial_frac each) at target 1 and target 2, and the
    remainder closed at the first close on/after `time_stop_days` calendar days.

    Same conservative conventions as the swing simulator (next-open entry,
    gaps fill at the open, stop checked before targets). return_pct is the
    size-weighted return of all tranches, net of slippage. exit_reason lists
    every tranche exit, e.g. 'target_1+time_stop'.
    """
    entry_idx = signal_idx + 1
    if entry_idx >= len(history):
        return None
    opens, highs, lows, closes = (history[c].to_numpy() for c in ("Open", "High", "Low", "Close"))
    dates = history.index
    entry = float(opens[entry_idx])
    entry_date = dates[entry_idx]
    stop = entry * (1 - stop_pct)
    t1, t2 = entry * (1 + target_1_pct), entry * (1 + target_2_pct)

    remaining, realised, reasons = 1.0, 0.0, []
    hit_t1 = hit_t2 = False
    exit_idx = entry_idx

    for i in range(entry_idx, len(history)):
        exit_idx = i
        o, h, l, c = float(opens[i]), float(highs[i]), float(lows[i]), float(closes[i])
        if i > entry_idx and o <= stop:
            realised += remaining * (o / entry - 1); remaining = 0.0; reasons.append("stop_loss")
            break
        if l <= stop:
            realised += remaining * (stop / entry - 1); remaining = 0.0; reasons.append("stop_loss")
            break
        for hit, level, name in ((hit_t1, t1, "target_1"), (hit_t2, t2, "target_2")):
            if not hit and h >= level and remaining > 0:
                if name == "target_2" and not hit_t1:
                    continue
                fill = max(level, o) if i > entry_idx else level
                size = min(partial_frac, remaining)
                realised += size * (fill / entry - 1); remaining -= size; reasons.append(name)
                if name == "target_1":
                    hit_t1 = True
                else:
                    hit_t2 = True
        if (dates[i] - entry_date).days >= time_stop_days:
            realised += remaining * (c / entry - 1); remaining = 0.0; reasons.append("time_stop")
            break

    if remaining > 0:   # data ended before an exit: mark the rest to the last close
        realised += remaining * (float(closes[exit_idx]) / entry - 1); reasons.append("end_of_data")

    net = realised - 2 * slippage_bps / 10_000
    return TradeResult(
        entry_date=entry_date.date().isoformat(),
        exit_date=dates[exit_idx].date().isoformat(),
        entry_price=round(entry, 4),
        exit_price=round(float(closes[exit_idx]), 4),
        return_pct=round(net, 6),
        exit_reason="+".join(reasons),
        bars_held=exit_idx - entry_idx + 1,
    )
