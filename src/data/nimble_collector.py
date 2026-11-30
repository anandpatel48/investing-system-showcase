"""
src/data/nimble_collector.py
────────────────────────────
Web research via the Nimble Search API (https://docs.nimbleway.com).
Returns articles in the same shape as news_collector so they are interchangeable.
"""

import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)

try:
    from config.settings import NIMBLE_API_KEY
except Exception:
    NIMBLE_API_KEY = ""

_NIMBLE_URL = "https://sdk.nimbleway.com/v2/search"
_TIMEOUT    = 30


def _time_range(days_back: int) -> str:
    """Map a lookback in days to Nimble's coarse time_range value."""
    return "day" if days_back <= 1 else "week" if days_back <= 7 else "month"


def search_nimble(
    ticker: str,
    company_name: Optional[str] = None,
    days_back: int = 7,
    max_articles: int = 10,
) -> list[dict]:
    """
    Search the web for recent news on *ticker* using Nimble.

    Returns a list of article dicts (title, description, url, source,
    published_at, sentiment, mock). Returns [] when NIMBLE_API_KEY is absent
    or the request fails, so callers can fall back to another source.
    """
    if not NIMBLE_API_KEY:
        logger.warning("[nimble] %s: NIMBLE_API_KEY missing — skipping", ticker)
        return []

    subject = f'{ticker.upper()} "{company_name}"' if company_name else ticker.upper()
    try:
        resp = requests.post(
            _NIMBLE_URL,
            headers={
                "Authorization": f"Bearer {NIMBLE_API_KEY}",
                "Content-Type":  "application/json",
            },
            json={
                "query":        f"{subject} stock news",
                "focus":        "news",
                "max_results":  max_articles,
                "time_range":   _time_range(days_back),
                "search_depth": "lite",
            },
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])

        articles = []
        for r in results[:max_articles]:
            url = r.get("url", "")
            extra = r.get("additional_data") or {}
            articles.append({
                "title":        r.get("title", ""),
                "description":  r.get("description") or (r.get("content") or "")[:500],
                "url":          url,
                "source":       extra.get("source") or (url.split("/")[2].removeprefix("www.") if url.count("/") >= 2 else ""),
                "published_at": extra.get("publish_date", ""),
                "sentiment":    "neutral",   # filled in by sentiment agent
                "mock":         False,
            })
        logger.debug("[nimble] %s: %d articles fetched", ticker, len(articles))
        return articles

    except Exception as exc:
        logger.warning("[nimble] %s: fetch failed (%s)", ticker, exc)
        return []
