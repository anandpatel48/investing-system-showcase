"""
src/data/reddit_collector.py
─────────────────────────────
Fetches recent posts from investing-related subreddits via PRAW.
Falls back to deterministic synthetic posts when PRAW credentials are absent.
"""

import logging
import hashlib
import re
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from config.settings import (
        REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT,
        REDDIT_SUBREDDITS, REDDIT_POST_LIMIT, REDDIT_MIN_SCORE, REDDIT_MIN_COMMENTS,
    )
except Exception:
    REDDIT_CLIENT_ID     = ""
    REDDIT_CLIENT_SECRET = ""
    REDDIT_USER_AGENT    = "InvestingBot/1.0"
    REDDIT_SUBREDDITS    = ["wallstreetbets", "stocks", "investing", "options"]
    REDDIT_POST_LIMIT    = 100
    REDDIT_MIN_SCORE     = 50
    REDDIT_MIN_COMMENTS  = 10


# ── Mock helpers ───────────────────────────────────────────────────────────

_MOCK_TITLES = [
    "Why I'm loading up on {ticker} calls — DD inside",
    "{ticker} is severely undervalued right now. Here's my analysis",
    "Just bought {ticker} — this could be a 10-bagger",
    "{ticker} earnings beat — why the dip is a gift",
    "Technical breakout forming on {ticker} — watch this level",
    "{ticker} institutional buying is off the charts this quarter",
    "Bear case for {ticker} — am I missing something?",
]

_MOCK_BODIES = [
    "Revenue growth is accelerating. Management is executing flawlessly. "
    "I've been tracking this for months and the setup looks perfect.",
    "Strong balance sheet, low debt, and free cash flow positive. "
    "The market is sleeping on this. My price target is significantly higher.",
    "Volume is picking up. RSI is not yet overbought. "
    "Catalyst coming next week. Loading more on dips.",
]


def _mock_posts(ticker: str, count: int = 5) -> list[dict]:
    """Return deterministic synthetic Reddit posts seeded by ticker."""
    idx = int(hashlib.md5(ticker.encode()).hexdigest(), 16) % len(_MOCK_TITLES)
    posts = []
    for i in range(min(count, len(_MOCK_TITLES))):
        t_idx = (idx + i) % len(_MOCK_TITLES)
        b_idx = i % len(_MOCK_BODIES)
        posts.append({
            "id":          f"mock_{ticker.lower()}_{i}",
            "subreddit":   REDDIT_SUBREDDITS[i % len(REDDIT_SUBREDDITS)],
            "title":       _MOCK_TITLES[t_idx].format(ticker=ticker.upper()),
            "body":        _MOCK_BODIES[b_idx],
            "score":       200 + i * 50,
            "num_comments": 30 + i * 10,
            "created_utc": (datetime.utcnow() - timedelta(hours=i * 8)).timestamp(),
            "url":         f"https://reddit.com/r/stocks/mock_{i}",
            "mock":        True,
        })
    return posts


# ── Live fetcher ───────────────────────────────────────────────────────────

def _build_praw_client():
    """
    Build and return a praw.Reddit read-only client.

    Raises RuntimeError if credentials are missing or PRAW is not installed.
    """
    if not REDDIT_CLIENT_ID or not REDDIT_CLIENT_SECRET:
        raise RuntimeError("PRAW credentials not configured")
    import praw
    return praw.Reddit(
        client_id=REDDIT_CLIENT_ID,
        client_secret=REDDIT_CLIENT_SECRET,
        user_agent=REDDIT_USER_AGENT,
        ratelimit_seconds=10,
    )


def _post_mentions_ticker(post_title: str, post_body: str, ticker: str) -> bool:
    """Return True if the ticker symbol appears as a standalone word in the post."""
    pattern = rf"\b{re.escape(ticker.upper())}\b"
    return bool(re.search(pattern, post_title.upper()) or
                re.search(pattern, (post_body or "").upper()))


def get_reddit_mentions(
    ticker: str,
    subreddits: Optional[list[str]] = None,
    post_limit: int = None,
    min_score: int = None,
    min_comments: int = None,
) -> list[dict]:
    """
    Fetch recent Reddit posts that mention *ticker* from configured subreddits.

    Parameters
    ----------
    ticker       : Stock symbol to search for, e.g. "AAPL"
    subreddits   : Override list of subreddits (default: REDDIT_SUBREDDITS from settings)
    post_limit   : Posts to scan per subreddit (default: REDDIT_POST_LIMIT)
    min_score    : Minimum upvote score to include (default: REDDIT_MIN_SCORE)
    min_comments : Minimum comment count to include (default: REDDIT_MIN_COMMENTS)

    Returns a list of post dicts with keys:
        id, subreddit, title, body, score, num_comments, created_utc, url, mock.
    Falls back to mock posts when credentials are absent or PRAW fails.
    """
    subs    = subreddits  or REDDIT_SUBREDDITS
    limit   = post_limit  if post_limit  is not None else REDDIT_POST_LIMIT
    m_score = min_score   if min_score   is not None else REDDIT_MIN_SCORE
    m_cmts  = min_comments if min_comments is not None else REDDIT_MIN_COMMENTS

    try:
        reddit  = _build_praw_client()
        results = []
        for sub_name in subs:
            try:
                sub = reddit.subreddit(sub_name)
                for post in sub.hot(limit=limit):
                    if post.score < m_score or post.num_comments < m_cmts:
                        continue
                    body = getattr(post, "selftext", "") or ""
                    if not _post_mentions_ticker(post.title, body, ticker):
                        continue
                    results.append({
                        "id":           post.id,
                        "subreddit":    sub_name,
                        "title":        post.title,
                        "body":         body[:2000],   # truncate for storage
                        "score":        post.score,
                        "num_comments": post.num_comments,
                        "created_utc":  post.created_utc,
                        "url":          f"https://reddit.com{post.permalink}",
                        "mock":         False,
                    })
            except Exception as exc:
                logger.warning("[reddit] subreddit %s failed (%s)", sub_name, exc)

        logger.debug("[reddit] %s: %d posts found across %d subreddits",
                     ticker, len(results), len(subs))
        if not results:
            logger.warning("[reddit] %s: no posts returned — using mock", ticker)
            return _mock_posts(ticker)
        return results

    except Exception as exc:
        logger.warning("[reddit] %s: PRAW unavailable (%s) — using mock", ticker, exc)
        return _mock_posts(ticker)


def get_mention_velocity(ticker: str, posts: Optional[list[dict]] = None) -> dict:
    """
    Compute mention count and a rough velocity metric for *ticker*.

    Parameters
    ----------
    ticker : Stock symbol
    posts  : Pre-fetched post list (fetches fresh if None)

    Returns a dict with keys: count, recent_count (last 24h), velocity_label.
    """
    try:
        if posts is None:
            posts = get_reddit_mentions(ticker)
        now = datetime.utcnow().timestamp()
        recent = [p for p in posts if (now - p.get("created_utc", 0)) < 86_400]
        count  = len(posts)
        r_count = len(recent)
        if count == 0:
            label = "none"
        elif r_count / max(count, 1) > 0.6:
            label = "spiking"
        elif r_count > 0:
            label = "moderate"
        else:
            label = "low"
        return {"count": count, "recent_count": r_count, "velocity_label": label}
    except Exception as exc:
        logger.warning("[reddit] %s: velocity calc failed (%s)", ticker, exc)
        return {"count": 0, "recent_count": 0, "velocity_label": "unknown"}
