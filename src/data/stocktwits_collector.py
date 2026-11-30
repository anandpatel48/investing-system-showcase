"""
src/data/stocktwits_collector.py
─────────────────────────────────
Social sentiment from Stocktwits' public symbol stream (no API key).

Replaces the Reddit collector: Reddit now requires approval for new API apps.
Stocktwits is also better-shaped data for this job — users tag their own posts
Bullish or Bearish, so the bull/bear ratio is measured, not inferred from text.

Velocity: the stream returns the latest ~30 messages, which for a popular
ticker can span only minutes, so "posts in the last 24h" is meaningless.
Instead we measure messages per hour across the fetched window and compare it
to the ticker's own trailing baseline (stored in the signals table). With too
little history the spike ratio is None and downstream scoring treats it as neutral.

This is an unofficial public endpoint; on any failure the collector returns
deterministic mock data flagged mock=True (never shown to the research agent).
"""

import hashlib
import logging
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.settings import (
    STOCKTWITS_BASE_URL,
    STOCKTWITS_MIN_BASELINE_POINTS,
    STOCKTWITS_TIMEOUT_SECS,
)

logger = logging.getLogger(__name__)

_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; InvestingSystem/1.0)", "Accept": "application/json"}


# ── Mock ───────────────────────────────────────────────────────────────────

def _mock_messages(ticker: str, count: int = 20) -> list[dict]:
    """Deterministic synthetic messages, flagged mock=True."""
    seed = int(hashlib.md5(ticker.encode()).hexdigest(), 16)
    now = datetime.now(timezone.utc)
    tags = ["Bullish", "Bearish", None, "Bullish", None]
    return [{
        "id": seed % 10_000_000 + i,
        "created_at": (now - timedelta(minutes=15 * i)).isoformat(),
        "body": f"${ticker.upper()} synthetic placeholder message {i + 1}",
        "sentiment": tags[(seed + i) % len(tags)],
        "likes": (seed + i) % 7,
        "user_followers": (seed + i * 37) % 2000,
        "mock": True,
    } for i in range(count)]


# ── Fetch ──────────────────────────────────────────────────────────────────

def _parse_message(m: dict) -> dict:
    sent = ((m.get("entities") or {}).get("sentiment") or {}).get("basic")
    return {
        "id": m.get("id"),
        "created_at": m.get("created_at"),
        "body": (m.get("body") or "")[:500],
        "sentiment": sent if sent in ("Bullish", "Bearish") else None,
        "likes": int(((m.get("likes") or {}).get("total")) or 0),
        "user_followers": int(((m.get("user") or {}).get("followers")) or 0),
        "mock": False,
    }


def get_stocktwits_messages(ticker: str) -> tuple[list[dict], dict]:
    """
    Fetch the latest messages for $TICKER.

    Returns (messages, meta). meta has watchlist_count and source ('stocktwits' | 'mock').
    """
    import requests
    url = f"{STOCKTWITS_BASE_URL}/streams/symbol/{ticker.upper()}.json"
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=STOCKTWITS_TIMEOUT_SECS)
        resp.raise_for_status()
        data = resp.json()
        msgs = [_parse_message(m) for m in data.get("messages") or []]
        if not msgs:
            raise ValueError("empty message stream")
        meta = {"watchlist_count": (data.get("symbol") or {}).get("watchlist_count"), "source": "stocktwits"}
        logger.debug("[stocktwits] %s: %d messages", ticker, len(msgs))
        return msgs, meta
    except Exception as exc:
        logger.warning("[stocktwits] %s: fetch failed (%s) — using mock", ticker, exc)
        return _mock_messages(ticker), {"watchlist_count": None, "source": "mock"}


# ── Summary ────────────────────────────────────────────────────────────────

def _ts(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def summarise_social(
    messages: list[dict],
    meta: Optional[dict] = None,
    baseline_rates: Optional[list[float]] = None,
    min_baseline_points: int = STOCKTWITS_MIN_BASELINE_POINTS,
) -> dict[str, Any]:
    """
    Summarise a message list into counts, the self-tagged bull ratio, posting
    rate and a spike ratio versus the ticker's trailing baseline rate.

    Keys: source, count, tagged, bullish, bearish, bull_ratio, msgs_per_hour,
    baseline_msgs_per_hour, spike_ratio, velocity_label, watchlist_count.
    """
    meta = meta or {}
    bull = sum(1 for m in messages if m.get("sentiment") == "Bullish")
    bear = sum(1 for m in messages if m.get("sentiment") == "Bearish")
    tagged = bull + bear

    stamps = sorted(t for t in (_ts(m.get("created_at")) for m in messages) if t)
    rate = None
    if len(stamps) >= 2:
        hours = max((stamps[-1] - stamps[0]).total_seconds() / 3600, 1 / 60)
        rate = round((len(stamps) - 1) / hours, 3)

    history = [r for r in (baseline_rates or []) if r]
    baseline = statistics.median(history) if len(history) >= min_baseline_points else None
    spike = round(rate / baseline, 3) if rate and baseline else None

    if spike is None:
        label = "unknown (building baseline)" if rate else "none"
    elif spike >= 2.0:
        label = "spiking"
    elif spike >= 1.3:
        label = "elevated"
    elif spike >= 0.7:
        label = "normal"
    else:
        label = "quiet"

    return {
        "source": meta.get("source", "stocktwits"),
        "count": len(messages),
        "tagged": tagged,
        "bullish": bull,
        "bearish": bear,
        "bull_ratio": round(bull / tagged, 3) if tagged else None,
        "msgs_per_hour": rate,
        "baseline_msgs_per_hour": round(baseline, 3) if baseline else None,
        "spike_ratio": spike,
        "velocity_label": label,
        "watchlist_count": meta.get("watchlist_count"),
    }
