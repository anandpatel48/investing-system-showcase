"""
src/scoring/score_helpers.py
─────────────────────────────
Numeric sub-score functions that don't require a Claude call.
These cover the data-driven components of both scoring streams.

Position stream  → compute_ownership_score()
Swing stream     → compute_volume_options_score(), compute_catalyst_score()
"""

import logging

logger = logging.getLogger(__name__)


def compute_ownership_score(insider_summary: dict) -> float:
    """
    Score institutional / insider ownership for the position stream (0–10).

    Scoring table:
      buy_count ≥ 3, sell_count == 0        → 9.0  (strong conviction buying)
      buy_count > sell_count by ≥ 2         → 7.5  (net buying)
      buy_count > sell_count by 1           → 6.5  (slight net buying)
      buy_count == sell_count (or both 0)   → 5.0  (neutral)
      sell_count > buy_count by 1           → 3.5  (slight net selling)
      sell_count > buy_count by ≥ 2         → 2.5  (net selling)
      sell_count ≥ 3, buy_count == 0        → 1.5  (heavy distribution)

    Net shares bought vs sold adds a secondary ±0.5 adjustment.
    """
    try:
        buys  = int(insider_summary.get("buy_count", 0) or 0)
        sells = int(insider_summary.get("sell_count", 0) or 0)
        net   = buys - sells

        if buys >= 3 and sells == 0:
            score = 9.0
        elif net >= 2:
            score = 7.5
        elif net == 1:
            score = 6.5
        elif net == 0:
            score = 5.0
        elif net == -1:
            score = 3.5
        elif net <= -2:
            score = 2.5
        else:
            score = 5.0

        if sells >= 3 and buys == 0:
            score = 1.5

        # Secondary adjustment: large net share purchases = mild boost
        net_shares = insider_summary.get("net_shares", 0) or 0
        if net_shares > 50_000:
            score = min(10.0, score + 0.5)
        elif net_shares < -50_000:
            score = max(0.0, score - 0.5)

        return round(max(0.0, min(10.0, score)), 2)

    except Exception as exc:
        logger.warning("[score_helpers] ownership score failed: %s", exc)
        return 5.0   # neutral fallback


def compute_volume_options_score(
    options_summary: dict,
    options_pcr: dict,
    technicals: dict,
) -> float:
    """
    Score volume + options flow for the swing stream (0–10).

    Components:
      rel_volume (40%)         — relative volume vs 20-day average
      bullish_pct (25%)        — fraction of options flow that is calls
      put_call_ratio (20%)     — low PCR = call-heavy = bullish
      unusual_call_count (15%) — unusual call sweep activity
    """
    try:
        scores: list[tuple[float, float]] = []   # (sub_score, weight)

        # ── Relative volume ────────────────────────────────────────────────
        rel_vol = technicals.get("rel_volume") or 1.0
        if rel_vol >= 3.0:
            rv_score = 10.0
        elif rel_vol >= 2.0:
            rv_score = 8.5
        elif rel_vol >= 1.5:
            rv_score = 7.0
        elif rel_vol >= 1.0:
            rv_score = 5.5
        elif rel_vol >= 0.7:
            rv_score = 3.5
        else:
            rv_score = 1.5
        scores.append((rv_score, 0.40))

        # ── Bullish options pct ────────────────────────────────────────────
        bullish_pct = options_summary.get("bullish_pct", 0.5) or 0.5
        if bullish_pct >= 0.80:
            bp_score = 9.5
        elif bullish_pct >= 0.65:
            bp_score = 7.5
        elif bullish_pct >= 0.50:
            bp_score = 5.5
        elif bullish_pct >= 0.35:
            bp_score = 3.5
        else:
            bp_score = 1.5
        scores.append((bp_score, 0.25))

        # ── Put/call ratio ─────────────────────────────────────────────────
        pcr = options_pcr.get("put_call_ratio") or 0.8
        if pcr <= 0.5:
            pcr_score = 9.5
        elif pcr <= 0.7:
            pcr_score = 8.0
        elif pcr <= 0.9:
            pcr_score = 6.5
        elif pcr <= 1.1:
            pcr_score = 5.0
        elif pcr <= 1.3:
            pcr_score = 3.5
        else:
            pcr_score = 1.5
        scores.append((pcr_score, 0.20))

        # ── Unusual call count ─────────────────────────────────────────────
        uc = int(options_summary.get("unusual_call_count", 0) or 0)
        if uc >= 5:
            uc_score = 10.0
        elif uc >= 3:
            uc_score = 8.0
        elif uc >= 1:
            uc_score = 6.0
        else:
            uc_score = 4.0
        scores.append((uc_score, 0.15))

        composite = sum(s * w for s, w in scores)
        return round(max(0.0, min(10.0, composite)), 2)

    except Exception as exc:
        logger.warning("[score_helpers] volume_options score failed: %s", exc)
        return 5.0


def compute_catalyst_score(
    news: list[dict],
    options_summary: dict,
    social: dict,
) -> float:
    """
    Score near-term catalyst presence for the swing stream (0–10).

    A catalyst is any event that could accelerate price movement:
    earnings beat, product launch, upgrade, unusual options sweep, news spike.

    Components:
      news_positivity (40%)   — fraction of recent articles with positive sentiment
      news_volume (20%)       — number of articles in the last 24-48h
      options_signal (25%)    — unusual call count as catalyst proxy
      social_spike (15%)      — Stocktwits messages/hour vs the ticker's own
                                trailing baseline (spike_ratio). Without a
                                baseline yet → neutral. Legacy dicts with
                                count/recent_count are still accepted.

    No data → returns 5.0 (neutral).
    """
    try:
        scores: list[tuple[float, float]] = []

        # ── News positivity ────────────────────────────────────────────────
        if news:
            pos   = sum(1 for a in news if a.get("sentiment") == "positive")
            neg   = sum(1 for a in news if a.get("sentiment") == "negative")
            total = len(news)
            pos_ratio = pos / total
            if pos_ratio >= 0.8:
                np_score = 9.0
            elif pos_ratio >= 0.6:
                np_score = 7.5
            elif pos_ratio >= 0.4:
                np_score = 6.0
            elif pos_ratio >= 0.2:
                np_score = 4.0
            else:
                np_score = 2.0
            # Penalise if many negative articles
            if neg / total >= 0.5:
                np_score = max(1.0, np_score - 2.0)
        else:
            np_score = 5.0   # no news = neutral
        scores.append((np_score, 0.40))

        # ── News volume ────────────────────────────────────────────────────
        article_count = len(news)
        if article_count >= 10:
            nv_score = 9.0
        elif article_count >= 5:
            nv_score = 7.0
        elif article_count >= 2:
            nv_score = 5.0
        elif article_count == 1:
            nv_score = 3.5
        else:
            nv_score = 2.0
        scores.append((nv_score, 0.20))

        # ── Options catalyst signal ────────────────────────────────────────
        uc = int(options_summary.get("unusual_call_count", 0) or 0)
        if uc >= 5:
            oc_score = 10.0
        elif uc >= 3:
            oc_score = 8.0
        elif uc >= 1:
            oc_score = 6.5
        else:
            oc_score = 4.0
        scores.append((oc_score, 0.25))

        # ── Social velocity spike ──────────────────────────────────────────
        recent = int(social.get("recent_count", 0) or 0)
        total_mentions = int(social.get("count", 0) or 0)
        if "spike_ratio" in social:
            spike = social.get("spike_ratio")
            if spike is None:
                rv_score = 5.0
            elif spike >= 3.0:
                rv_score = 9.0
            elif spike >= 2.0:
                rv_score = 7.0
            elif spike >= 1.3:
                rv_score = 5.5
            else:
                rv_score = 4.0
        elif total_mentions > 0:
            velocity_ratio = recent / max(total_mentions, 1)
            if velocity_ratio >= 0.5:
                rv_score = 9.0
            elif velocity_ratio >= 0.3:
                rv_score = 7.0
            elif velocity_ratio >= 0.15:
                rv_score = 5.5
            else:
                rv_score = 4.0
        else:
            rv_score = 5.0
        scores.append((rv_score, 0.15))

        composite = sum(s * w for s, w in scores)
        return round(max(0.0, min(10.0, composite)), 2)

    except Exception as exc:
        logger.warning("[score_helpers] catalyst score failed: %s", exc)
        return 5.0
