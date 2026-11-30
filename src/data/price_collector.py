"""
src/data/price_collector.py
────────────────────────────
Fetches OHLCV price history and current quote via yfinance.
Falls back to synthetic deterministic data if yfinance fails or is unavailable.
"""

import logging
import hashlib
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ── Mock helpers ───────────────────────────────────────────────────────────

def _mock_seed(ticker: str) -> float:
    """Deterministic seed from ticker string so mocks are repeatable."""
    return (int(hashlib.md5(ticker.encode()).hexdigest(), 16) % 10000) / 100.0


def _mock_price_history(ticker: str, days: int = 90) -> pd.DataFrame:
    """Return a synthetic OHLCV DataFrame seeded by ticker name."""
    seed = _mock_seed(ticker)
    base = 50.0 + seed
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="B")
    import numpy as np
    rng = np.random.default_rng(int(seed * 100))
    closes = base + rng.normal(0, base * 0.02, size=days).cumsum()
    closes = closes.clip(base * 0.5, base * 3.0)
    highs  = closes * (1 + rng.uniform(0.001, 0.02, size=days))
    lows   = closes * (1 - rng.uniform(0.001, 0.02, size=days))
    opens  = lows + rng.uniform(0, 1, size=days) * (highs - lows)
    vols   = rng.integers(500_000, 5_000_000, size=days).astype(float)
    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
        index=dates,
    )


def _mock_quote(ticker: str) -> dict:
    """Return a synthetic current-quote dict seeded by ticker name."""
    seed = _mock_seed(ticker)
    price = 50.0 + seed
    return {
        "ticker":          ticker.upper(),
        "price":           round(price, 2),
        "open":            round(price * 0.998, 2),
        "day_high":        round(price * 1.015, 2),
        "day_low":         round(price * 0.985, 2),
        "volume":          int(seed * 100_000 + 1_000_000),
        "avg_volume_20d":  int(seed * 90_000  + 900_000),
        "market_cap":      round(price * 1e9, 0),
        "pe_ratio":        round(15.0 + seed * 0.3, 2),
        "52w_high":        round(price * 1.40, 2),
        "52w_low":         round(price * 0.65, 2),
        "source":          "mock",
    }


# ── Live fetchers ──────────────────────────────────────────────────────────

def get_price_history(ticker: str, days: int = 90) -> pd.DataFrame:
    """
    Fetch OHLCV daily price history for *ticker* covering the last *days* calendar days.

    Returns a DataFrame with columns [Open, High, Low, Close, Volume] indexed by date.
    Falls back to synthetic mock data on any error or missing dependency.
    """
    try:
        import yfinance as yf
        end   = datetime.today()
        start = end - timedelta(days=int(days * 1.5) + 10)   # pad: `days` is trading rows
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if df.empty:
            raise ValueError("Empty response from yfinance")
        # Flatten multi-level columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].tail(days)
        logger.debug("[price] %s: %d rows from yfinance", ticker, len(df))
        return df
    except Exception as exc:
        logger.warning("[price] %s: yfinance failed (%s) — using mock", ticker, exc)
        return _mock_price_history(ticker, days)


def get_current_quote(ticker: str) -> dict:
    """
    Fetch the latest quote snapshot for *ticker*.

    Returns a dict with keys: ticker, price, open, day_high, day_low, volume,
    avg_volume_20d, market_cap, pe_ratio, 52w_high, 52w_low, source.
    Falls back to mock on any error.
    """
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).fast_info
        price = float(info.last_price or info.previous_close or 0)
        if price == 0:
            raise ValueError("Zero price from yfinance")
        return {
            "ticker":         ticker.upper(),
            "price":          round(price, 2),
            "open":           round(float(info.open or price), 2),
            "day_high":       round(float(info.day_high or price), 2),
            "day_low":        round(float(info.day_low  or price), 2),
            "volume":         int(info.last_volume or 0),
            "avg_volume_20d": int(info.three_month_average_volume or 0),
            "market_cap":     float(info.market_cap or 0),
            "pe_ratio":       None,
            "52w_high":       round(float(info.year_high or price), 2),
            "52w_low":        round(float(info.year_low  or price), 2),
            "source":         "yfinance",
        }
    except Exception as exc:
        logger.warning("[price] %s: quote failed (%s) — using mock", ticker, exc)
        return _mock_quote(ticker)


def compute_relative_volume(ticker: str, history: Optional[pd.DataFrame] = None) -> float:
    """
    Return today's volume divided by the 20-day average volume.

    If *history* is provided it is used directly; otherwise a fresh fetch is made.
    Returns 1.0 on error.
    """
    try:
        df = history if history is not None else get_price_history(ticker, days=25)
        avg_vol = df["Volume"].iloc[:-1].tail(20).mean()
        if avg_vol == 0:
            return 1.0
        return round(float(df["Volume"].iloc[-1]) / float(avg_vol), 3)
    except Exception as exc:
        logger.warning("[price] %s: rel_volume failed (%s)", ticker, exc)
        return 1.0
