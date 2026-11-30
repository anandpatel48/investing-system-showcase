"""
src/backtest/data.py
─────────────────────
Historical daily OHLCV loader for the backtest.

Prices are the only input that can be reconstructed exactly as of a past
date for free, which is why the backtest is scoped to the price-derived
(technical) signal. Downloads are cached as CSV under data/raw/prices so
reruns are deterministic and offline-capable.
"""

import logging
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.settings import DATA_RAW_DIR

logger = logging.getLogger(__name__)

PRICE_CACHE_DIR = Path(DATA_RAW_DIR) / "prices"
_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def _cache_file(ticker: str, start: date, end: date) -> Path:
    return PRICE_CACHE_DIR / f"{ticker.upper()}_{start.isoformat()}_{end.isoformat()}.csv"


def load_history(
    ticker: str,
    start: date,
    end: Optional[date] = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    Return split/dividend-adjusted daily OHLCV for `ticker` between start and end.

    Raises ValueError if no data is available — the backtest must never fall
    back to synthetic prices, since mock data would make the results meaningless.
    """
    end = end or date.today()
    path = _cache_file(ticker, start, end)
    if path.exists() and not refresh:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df[_COLUMNS]

    import yfinance as yf
    df = yf.download(
        ticker, start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
        progress=False, auto_adjust=True,
    )
    if df is None or df.empty:
        raise ValueError(f"no price history returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[_COLUMNS].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)

    PRICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    logger.info("[backtest] %s: %d rows %s → %s", ticker, len(df), df.index[0].date(), df.index[-1].date())
    return df


def load_universe(
    tickers: list[str],
    start: date,
    end: Optional[date] = None,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load histories for every ticker; tickers that fail are logged and skipped."""
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        try:
            out[t.upper()] = load_history(t, start, end, refresh)
        except Exception as exc:
            logger.error("[backtest] %s: history unavailable (%s) — skipped", t, exc)
    return out
