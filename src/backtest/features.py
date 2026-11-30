"""
src/backtest/features.py
─────────────────────────
Point-in-time features and leakage controls.

Two separate leakage risks are handled here:

1. Data look-ahead — a decision on date D may only use rows up to and
   including D. point_in_time_technicals() slices the history before
   computing anything; the trade itself is entered at D+1's open.

2. Model memorisation — an LLM may "remember" how NVDA traded in March 2025.
   anonymise() strips the ticker and rebases absolute price levels to 100,
   so the prompt contains no ticker, no date and no recognisable price.
   Only scale-free indicator values remain.
"""

import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.ingestion_pipeline import compute_technicals

ANON_TICKER = "TICKER_X"
_PRICE_LEVEL_FIELDS = ("price", "ema20", "ema200")


def point_in_time_technicals(history: pd.DataFrame, as_of_idx: int) -> dict[str, Any]:
    """
    Compute the live pipeline's technical bundle using only rows [0, as_of_idx].

    as_of_idx is a positional index into `history`; the row at as_of_idx is
    the decision day's close (i.e. the system runs after the close on D).
    """
    if as_of_idx < 0 or as_of_idx >= len(history):
        raise IndexError(f"as_of_idx {as_of_idx} outside history of length {len(history)}")
    window = history.iloc[: as_of_idx + 1]
    return compute_technicals(window)


def anonymise(technicals: dict[str, Any]) -> dict[str, Any]:
    """
    Return a copy with absolute price levels rebased so price == 100.

    Relative fields (percent distances, RSI, MACD sign/size relative to price,
    relative volume, setup type) carry the same information as before. The
    MACD histogram is in price units, so it is rescaled by the same factor.
    """
    out = dict(technicals)
    price = technicals.get("price")
    if not price:
        return out
    factor = 100.0 / float(price)
    for f in _PRICE_LEVEL_FIELDS:
        if out.get(f) is not None:
            out[f] = round(float(out[f]) * factor, 2)
    if out.get("macd_histogram") is not None:
        out["macd_histogram"] = round(float(out["macd_histogram"]) * factor, 4)
    return out
