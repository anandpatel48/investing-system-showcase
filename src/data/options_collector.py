"""
src/data/options_collector.py
──────────────────────────────
Fetches unusual options flow from the Unusual Whales API.
Falls back to deterministic synthetic data when UNUSUAL_WHALES_KEY is absent.
"""

import logging
import hashlib
from datetime import datetime, timedelta
from typing import Optional

import requests

logger = logging.getLogger(__name__)

try:
    from config.settings import UNUSUAL_WHALES_KEY
except Exception:
    UNUSUAL_WHALES_KEY = ""

_UW_BASE    = "https://api.unusualwhales.com/api"
_TIMEOUT    = 10


# ── Mock helpers ───────────────────────────────────────────────────────────

def _seed(ticker: str) -> int:
    return int(hashlib.md5(ticker.encode()).hexdigest(), 16) % 100


def _mock_options_flow(ticker: str, count: int = 5) -> list[dict]:
    """Return deterministic synthetic options flow records seeded by ticker."""
    s      = _seed(ticker)
    price  = 50.0 + s
    trades = []
    for i in range(count):
        is_call  = (s + i) % 3 != 0   # mostly calls
        exp_days = 14 * (i + 1)
        strike   = round(price * (1.0 + 0.05 * (i - 2)), 2)
        premium  = round(price * 0.03 * (i + 1) * (1 + s / 200), 2)
        size     = int(100 + s * 5 * (i + 1))
        trades.append({
            "ticker":         ticker.upper(),
            "timestamp":      (datetime.utcnow() - timedelta(hours=i * 2)).isoformat(),
            "expiry":         (datetime.utcnow() + timedelta(days=exp_days)).strftime("%Y-%m-%d"),
            "strike":         strike,
            "contract_type":  "call" if is_call else "put",
            "premium":        premium,
            "size":           size,
            "open_interest":  size * 10,
            "implied_vol":    round(0.25 + s / 400 + i * 0.02, 4),
            "sentiment":      "bullish" if is_call else "bearish",
            "unusual_score":  round(6.0 + (s % 4), 1),
            "source":         "mock",
        })
    return trades


def _mock_put_call_ratio(ticker: str) -> dict:
    """Return a deterministic synthetic put/call ratio for *ticker*."""
    s = _seed(ticker)
    pcr = round(0.5 + s / 200, 3)
    return {
        "ticker":         ticker.upper(),
        "put_call_ratio": pcr,
        "call_volume":    int(10000 + s * 100),
        "put_volume":     int((10000 + s * 100) * pcr),
        "date":           datetime.utcnow().strftime("%Y-%m-%d"),
        "source":         "mock",
    }


# ── Live fetchers ──────────────────────────────────────────────────────────

def _uw_get(path: str, params: dict = None) -> Optional[dict]:
    """
    Make a GET request to the Unusual Whales API.

    Returns the parsed JSON response or None on failure.
    """
    if not UNUSUAL_WHALES_KEY:
        return None
    url     = f"{_UW_BASE}/{path.lstrip('/')}"
    headers = {"Authorization": f"Bearer {UNUSUAL_WHALES_KEY}"}
    try:
        resp = requests.get(url, headers=headers, params=params or {}, timeout=_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        logger.warning("[options] UW request failed (%s)", exc)
        return None


def get_options_flow(ticker: str, days_back: int = 3, limit: int = 20) -> list[dict]:
    """
    Fetch recent unusual options flow for *ticker* from Unusual Whales.

    Parameters
    ----------
    ticker    : Stock symbol, e.g. "AAPL"
    days_back : How many calendar days of flow to fetch (default 3)
    limit     : Maximum number of records to return (default 20)

    Returns a list of flow dicts with keys:
        ticker, timestamp, expiry, strike, contract_type, premium, size,
        open_interest, implied_vol, sentiment, unusual_score, source.
    Falls back to mock data when the API key is absent or the request fails.
    """
    if not UNUSUAL_WHALES_KEY:
        logger.warning("[options] %s: UNUSUAL_WHALES_KEY missing — using mock", ticker)
        return _mock_options_flow(ticker)

    data = _uw_get(f"stock/{ticker.upper()}/options-flow", {"limit": limit})
    if not data:
        logger.warning("[options] %s: flow fetch failed — using mock", ticker)
        return _mock_options_flow(ticker)

    cutoff = datetime.utcnow() - timedelta(days=days_back)
    results = []
    for item in (data.get("data") or data if isinstance(data, list) else []):
        try:
            ts = item.get("created_at") or item.get("timestamp", "")
            if ts:
                try:
                    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    if dt.replace(tzinfo=None) < cutoff:
                        continue
                except ValueError:
                    pass
            results.append({
                "ticker":        ticker.upper(),
                "timestamp":     ts,
                "expiry":        item.get("expiration_date", ""),
                "strike":        float(item.get("strike", 0)),
                "contract_type": item.get("call_put", item.get("contract_type", "")).lower(),
                "premium":       float(item.get("premium", 0)),
                "size":          int(item.get("size", item.get("volume", 0))),
                "open_interest": int(item.get("open_interest", 0)),
                "implied_vol":   float(item.get("implied_volatility", item.get("iv", 0))),
                "sentiment":     item.get("sentiment", "neutral"),
                "unusual_score": float(item.get("score", 0)),
                "source":        "unusual_whales",
            })
        except Exception as exc:
            logger.debug("[options] skipping malformed flow item: %s", exc)

    logger.debug("[options] %s: %d flow records fetched", ticker, len(results))
    return results[:limit] if results else _mock_options_flow(ticker)


def get_put_call_ratio(ticker: str) -> dict:
    """
    Fetch the current put/call ratio for *ticker*.

    Returns a dict with keys: ticker, put_call_ratio, call_volume, put_volume, date, source.
    Falls back to mock data when the API key is absent or the request fails.
    """
    if not UNUSUAL_WHALES_KEY:
        logger.warning("[options] %s: UNUSUAL_WHALES_KEY missing — mock PCR", ticker)
        return _mock_put_call_ratio(ticker)

    data = _uw_get(f"stock/{ticker.upper()}/options-volume")
    if not data:
        return _mock_put_call_ratio(ticker)

    try:
        inner = data.get("data", data)
        calls = float(inner.get("call_volume", inner.get("calls", 1)))
        puts  = float(inner.get("put_volume",  inner.get("puts",  1)))
        pcr   = round(puts / max(calls, 1), 3)
        return {
            "ticker":         ticker.upper(),
            "put_call_ratio": pcr,
            "call_volume":    int(calls),
            "put_volume":     int(puts),
            "date":           datetime.utcnow().strftime("%Y-%m-%d"),
            "source":         "unusual_whales",
        }
    except Exception as exc:
        logger.warning("[options] %s: PCR parse failed (%s) — mock", ticker, exc)
        return _mock_put_call_ratio(ticker)


def summarise_options_flow(flow: list[dict]) -> dict:
    """
    Summarise a list of options flow records.

    Parameters
    ----------
    flow : List of flow dicts as returned by get_options_flow()

    Returns a dict with keys:
        call_count, put_count, call_premium, put_premium,
        unusual_call_count (score >= 7), bullish_pct.
    """
    try:
        calls = [f for f in flow if f.get("contract_type", "").lower() == "call"]
        puts  = [f for f in flow if f.get("contract_type", "").lower() == "put"]
        unusual_calls = [c for c in calls if c.get("unusual_score", 0) >= 7.0]
        total = len(flow)
        return {
            "call_count":         len(calls),
            "put_count":          len(puts),
            "call_premium":       sum(f.get("premium", 0) for f in calls),
            "put_premium":        sum(f.get("premium", 0) for f in puts),
            "unusual_call_count": len(unusual_calls),
            "bullish_pct":        round(len(calls) / max(total, 1), 3),
        }
    except Exception as exc:
        logger.warning("[options] summarise failed (%s)", exc)
        return {
            "call_count": 0, "put_count": 0,
            "call_premium": 0, "put_premium": 0,
            "unusual_call_count": 0, "bullish_pct": 0.5,
        }
