"""
src/data/news_collector.py
───────────────────────────
Fetches recent news articles via NewsAPI.
Falls back to deterministic synthetic articles when NEWS_API_KEY is absent.
"""

import logging
import hashlib
from datetime import datetime, timedelta
from typing import Optional

import requests

logger = logging.getLogger(__name__)

try:
    from config.settings import NEWS_API_KEY
except Exception:
    NEWS_API_KEY = ""

_NEWS_BASE = "https://newsapi.org/v2/everything"
_TIMEOUT   = 10


# ── Mock helpers ───────────────────────────────────────────────────────────

_MOCK_HEADLINES = [
    "{ticker} beats earnings estimates; shares rally after hours",
    "{ticker} announces expansion into new markets, analysts optimistic",
    "{ticker} reports strong quarterly revenue growth",
    "{ticker} upgrades guidance for fiscal year amid robust demand",
    "{ticker} faces regulatory scrutiny; stock dips briefly",
    "{ticker} partners with major tech firm on AI initiative",
    "{ticker} insider buying signals confidence in growth trajectory",
    "{ticker} analyst upgrades to Buy on improving margins",
]

_MOCK_SENTIMENTS = ["positive", "positive", "positive", "positive",
                    "neutral", "positive", "positive", "positive"]


def _mock_articles(ticker: str, count: int = 5) -> list[dict]:
    """Return deterministic synthetic news articles seeded by ticker."""
    idx = int(hashlib.md5(ticker.encode()).hexdigest(), 16) % len(_MOCK_HEADLINES)
    articles = []
    for i in range(min(count, len(_MOCK_HEADLINES))):
        hl_idx = (idx + i) % len(_MOCK_HEADLINES)
        articles.append({
            "title":       _MOCK_HEADLINES[hl_idx].format(ticker=ticker.upper()),
            "description": f"Synthetic news item {i+1} for {ticker.upper()}.",
            "url":         f"https://mock.news/{ticker.lower()}-article-{i+1}",
            "source":      "MockNews",
            "published_at": (datetime.utcnow() - timedelta(hours=i * 6)).isoformat(),
            "sentiment":   _MOCK_SENTIMENTS[hl_idx],
            "mock":        True,
        })
    return articles


# ── Live fetcher ───────────────────────────────────────────────────────────

def get_news_articles(
    ticker: str,
    company_name: Optional[str] = None,
    days_back: int = 7,
    max_articles: int = 10,
) -> list[dict]:
    """
    Fetch recent news articles mentioning *ticker* (and optionally *company_name*).

    Parameters
    ----------
    ticker       : Stock symbol, e.g. "AAPL"
    company_name : Optional company name to widen the query
    days_back    : How many calendar days to look back (default 7)
    max_articles : Maximum number of articles to return (default 10)

    Returns a list of article dicts with keys:
        title, description, url, source, published_at, sentiment, mock.
    Falls back to mock articles when NEWS_API_KEY is absent or the request fails.
    """
    from src.data.nimble_collector import search_nimble
    nimble = search_nimble(ticker, company_name, days_back, max_articles)
    if nimble:
        return nimble

    if not NEWS_API_KEY:
        logger.warning("[news] %s: NEWS_API_KEY missing — using mock", ticker)
        return _mock_articles(ticker, max_articles)

    query = ticker.upper()
    if company_name:
        query = f"{query} OR \"{company_name}\""

    from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    try:
        resp = requests.get(
            _NEWS_BASE,
            params={
                "q":        query,
                "from":     from_date,
                "sortBy":   "publishedAt",
                "language": "en",
                "pageSize": max_articles,
                "apiKey":   NEWS_API_KEY,
            },
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "ok":
            raise ValueError(data.get("message", "Unknown NewsAPI error"))

        articles = []
        for art in data.get("articles", [])[:max_articles]:
            articles.append({
                "title":        art.get("title", ""),
                "description":  art.get("description", ""),
                "url":          art.get("url", ""),
                "source":       art.get("source", {}).get("name", ""),
                "published_at": art.get("publishedAt", ""),
                "sentiment":    "neutral",   # filled in by sentiment agent
                "mock":         False,
            })
        logger.debug("[news] %s: %d articles fetched", ticker, len(articles))
        return articles

    except Exception as exc:
        logger.warning("[news] %s: fetch failed (%s) — using mock", ticker, exc)
        return _mock_articles(ticker, max_articles)
