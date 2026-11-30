"""
src/data/ingestion_pipeline.py
────────────────────────────────
Orchestrates all Phase 2 data collectors into a single per-ticker data bundle.
Results are stored in the database signals table and returned as a dict.
"""

import logging
from datetime import date
from typing import Optional

logger = logging.getLogger(__name__)

from src.data.price_collector   import get_price_history, get_current_quote, compute_relative_volume
from src.data.fmp_collector     import get_all_fundamentals, summarise_fundamentals
from src.data.news_collector    import get_news_articles
from src.data.stocktwits_collector import get_stocktwits_messages, summarise_social
from src.data.edgar_collector   import get_insider_trades, summarise_insider_activity
from src.data.options_collector import get_options_flow, get_put_call_ratio, summarise_options_flow
from src.data.earnings_collector import get_days_to_earnings
from src.utils.database         import get_social_rate_history, upsert_ticker, insert_signals


# ── Technical indicator helpers ────────────────────────────────────────────

def _compute_ema(series, period: int):
    """Compute exponential moving average; returns pandas Series."""
    return series.ewm(span=period, adjust=False).mean()


def _compute_rsi(closes, period: int = 14) -> float:
    """Compute RSI for the last row; returns float."""
    try:
        delta  = closes.diff().dropna()
        gain   = delta.clip(lower=0)
        loss   = (-delta).clip(lower=0)
        avg_g  = gain.ewm(alpha=1 / period, adjust=False).mean().iloc[-1]
        avg_l  = loss.ewm(alpha=1 / period, adjust=False).mean().iloc[-1]
        if avg_l == 0:
            return 100.0
        return round(100.0 - 100.0 / (1.0 + avg_g / avg_l), 2)
    except Exception:
        return 50.0   # neutral default


def _compute_macd_histogram(closes) -> float:
    """Return the most recent MACD histogram value (EMA12 - EMA26 - signal9)."""
    try:
        ema12    = _compute_ema(closes, 12)
        ema26    = _compute_ema(closes, 26)
        macd     = ema12 - ema26
        signal   = _compute_ema(macd, 9)
        return round(float((macd - signal).iloc[-1]), 4)
    except Exception:
        return 0.0


def _derive_setup_type(price: float, ema20: float, ema200: float, rsi: float) -> str:
    """Classify chart setup as breakout, pullback, range, or breakdown."""
    if price > ema20 * 1.02 and ema20 > ema200:
        return "breakout"
    if ema20 * 0.97 <= price <= ema20 * 1.02 and price > ema200:
        return "pullback"
    if price < ema20 * 0.97 and price < ema200:
        return "breakdown"
    return "range"


PRICE_HISTORY_DAYS = 320


def compute_technicals(history, price: Optional[float] = None) -> dict:
    """
    Compute the technical indicator bundle from an OHLCV DataFrame.

    Pure function of its input — the live pipeline and the backtest both call
    it, so a backtest decision on date D sees exactly what the live system would
    have seen on D (given history truncated at D).

    price defaults to the last close. ema200 is None when fewer than 200 rows
    are available rather than silently substituting a shorter average.
    """
    closes = history["Close"]
    price  = float(price if price is not None else closes.iloc[-1])
    ema20  = float(_compute_ema(closes, 20).iloc[-1])
    ema200 = float(_compute_ema(closes, 200).iloc[-1]) if len(closes) >= 200 else None
    rsi    = _compute_rsi(closes)
    macd_h = _compute_macd_histogram(closes)

    vols    = history["Volume"]
    avg_vol = float(vols.iloc[:-1].tail(20).mean()) if len(vols) > 1 else 0.0
    rel_vol = round(float(vols.iloc[-1]) / avg_vol, 3) if avg_vol else 1.0

    # Fall back to the 20 EMA for setup classification when 200 EMA is unavailable
    ema200_for_setup = ema200 if ema200 is not None else ema20
    return {
        "price":           round(price, 2),
        "ema20":           round(ema20, 2),
        "ema200":          round(ema200, 2) if ema200 is not None else None,
        "rsi_14":          rsi,
        "macd_histogram":  macd_h,
        "rel_volume":      rel_vol,
        "price_vs_20ema":  round((price - ema20) / ema20 * 100, 2),
        "price_vs_200ema": round((price - ema200) / ema200 * 100, 2) if ema200 else None,
        "setup_type":      _derive_setup_type(price, ema20, ema200_for_setup, rsi),
    }


# ── Main ingestion function ────────────────────────────────────────────────

def ingest_ticker(
    ticker: str,
    run_date: Optional[str] = None,
    store_signals: bool = True,
) -> dict:
    """
    Run the full Phase 2 data ingestion for *ticker*.

    Fetches price history, fundamentals, news, Stocktwits, insider trades, and options flow.
    Computes derived technical indicators and summarises each source.
    Stores raw signals in the database if *store_signals* is True.

    Parameters
    ----------
    ticker        : Stock symbol, e.g. "AAPL"
    run_date      : ISO date string for the run (defaults to today)
    store_signals : Whether to persist signals to the DB (default True)

    Returns a dict with top-level keys:
        ticker, run_date, quote, price_history, fundamentals,
        news, social, social_summary, insider, options, signals.
    """
    run_date = run_date or date.today().isoformat()
    bundle: dict = {"ticker": ticker.upper(), "run_date": run_date, "errors": []}

    # ── Price ──────────────────────────────────────────────────────────────
    try:
        # 200 EMA needs ~300 trading days of history to be meaningful
        history = get_price_history(ticker, days=PRICE_HISTORY_DAYS)
        quote   = get_current_quote(ticker)
        bundle["quote"]         = quote
        bundle["price_history"] = history
        bundle["technicals"]    = compute_technicals(history, price=quote["price"])
        logger.debug("[ingest] %s: price + technicals OK", ticker)
    except Exception as exc:
        logger.error("[ingest] %s: price collection failed: %s", ticker, exc)
        bundle["errors"].append(f"price: {exc}")
        bundle["quote"]      = {}
        bundle["technicals"] = {}

    # ── Fundamentals ───────────────────────────────────────────────────────
    try:
        fundamentals        = get_all_fundamentals(ticker)
        bundle["fundamentals"] = fundamentals
        bundle["fundamental_summary"] = summarise_fundamentals(fundamentals)
        logger.debug("[ingest] %s: fundamentals OK", ticker)
    except Exception as exc:
        logger.error("[ingest] %s: fundamentals failed: %s", ticker, exc)
        bundle["errors"].append(f"fundamentals: {exc}")
        bundle["fundamentals"]        = {}
        bundle["fundamental_summary"] = {}

    # ── News ───────────────────────────────────────────────────────────────
    try:
        articles       = get_news_articles(ticker)
        bundle["news"] = articles
        logger.debug("[ingest] %s: news OK (%d articles)", ticker, len(articles))
    except Exception as exc:
        logger.error("[ingest] %s: news failed: %s", ticker, exc)
        bundle["errors"].append(f"news: {exc}")
        bundle["news"] = []

    # ── Social (Stocktwits) ────────────────────────────────────────────────
    try:
        messages, meta = get_stocktwits_messages(ticker)
        try:
            history = get_social_rate_history(ticker)
        except Exception:
            history = []
        bundle["social"]         = messages
        bundle["social_summary"] = summarise_social(messages, meta, history)
        logger.debug("[ingest] %s: social OK (%d messages, %s)", ticker, len(messages), meta["source"])
    except Exception as exc:
        logger.error("[ingest] %s: social failed: %s", ticker, exc)
        bundle["errors"].append(f"social: {exc}")
        bundle["social"]         = []
        bundle["social_summary"] = {}

    # ── Insider trades ─────────────────────────────────────────────────────
    try:
        trades              = get_insider_trades(ticker)
        insider_summary     = summarise_insider_activity(trades)
        bundle["insider"]   = trades
        bundle["insider_summary"] = insider_summary
        logger.debug("[ingest] %s: insider OK (%d trades)", ticker, len(trades))
    except Exception as exc:
        logger.error("[ingest] %s: insider failed: %s", ticker, exc)
        bundle["errors"].append(f"insider: {exc}")
        bundle["insider"]         = []
        bundle["insider_summary"] = {}

    # ── Options flow ───────────────────────────────────────────────────────
    try:
        flow              = get_options_flow(ticker)
        pcr               = get_put_call_ratio(ticker)
        opts_summary      = summarise_options_flow(flow)
        bundle["options"] = flow
        bundle["options_pcr"]     = pcr
        bundle["options_summary"] = opts_summary
        logger.debug("[ingest] %s: options OK (%d records)", ticker, len(flow))
    except Exception as exc:
        logger.error("[ingest] %s: options failed: %s", ticker, exc)
        bundle["errors"].append(f"options: {exc}")
        bundle["options"]         = []
        bundle["options_pcr"]     = {}
        bundle["options_summary"] = {}

    # ── Earnings ───────────────────────────────────────────────────────────
    try:
        bundle["days_to_earnings"] = get_days_to_earnings(ticker)
        logger.debug("[ingest] %s: earnings OK (%s days out)", ticker, bundle["days_to_earnings"])
    except Exception as exc:
        logger.error("[ingest] %s: earnings failed: %s", ticker, exc)
        bundle["errors"].append(f"earnings: {exc}")
        bundle["days_to_earnings"] = None

    # ── Flatten to signals dict and persist ───────────────────────────────
    tech = bundle.get("technicals", {})
    fund = bundle.get("fundamental_summary", {})
    soc  = bundle.get("social_summary", {})
    real_social = soc.get("source") == "stocktwits"   # never let mock data into the baseline
    ins  = bundle.get("insider_summary", {})
    opts = bundle.get("options_summary", {})
    pcr_val = bundle.get("options_pcr", {}).get("put_call_ratio")

    signals = {
        # Technical
        "price_vs_20ema":      tech.get("price_vs_20ema"),
        "price_vs_200ema":     tech.get("price_vs_200ema"),
        "rsi_14":              tech.get("rsi_14"),
        "macd_histogram":      tech.get("macd_histogram"),
        "rel_volume":          tech.get("rel_volume"),
        "setup_type":          tech.get("setup_type"),
        # Fundamental
        "revenue_growth_pct":  fund.get("revenue_growth_pct"),
        "gross_margin_pct":    fund.get("gross_margin_pct"),
        "fcf_yield":           fund.get("fcf_yield_pct"),      # percent
        "debt_to_equity":      fund.get("debt_to_equity"),
        # Insider
        "insider_buy_count_90d":  ins.get("buy_count"),
        "insider_sell_count_90d": ins.get("sell_count"),
        # Options / volume
        "unusual_call_volume": opts.get("unusual_call_count"),
        "put_call_ratio":      pcr_val,
        # Social (Stocktwits)
        "social_message_count": soc.get("count") if real_social else None,
        "social_msgs_per_hour": soc.get("msgs_per_hour") if real_social else None,
        "social_bull_ratio":    soc.get("bull_ratio") if real_social else None,
        "social_spike_ratio":   soc.get("spike_ratio") if real_social else None,
        # Earnings
        "days_to_earnings":    bundle.get("days_to_earnings"),
    }
    bundle["signals"] = signals

    if store_signals:
        try:
            upsert_ticker(ticker)
            insert_signals(ticker, run_date, signals)
            logger.debug("[ingest] %s: signals stored", ticker)
        except Exception as exc:
            logger.error("[ingest] %s: DB write failed: %s", ticker, exc)
            bundle["errors"].append(f"db: {exc}")

    if bundle["errors"]:
        logger.warning("[ingest] %s: completed with %d error(s): %s",
                       ticker, len(bundle["errors"]), bundle["errors"])
    else:
        logger.info("[ingest] %s: ingestion complete", ticker)

    return bundle


def ingest_watchlist(tickers: list[str], run_date: Optional[str] = None) -> list[dict]:
    """
    Run ingest_ticker() for every ticker in *tickers*.

    Parameters
    ----------
    tickers  : List of stock symbols
    run_date : ISO date string shared across all runs (defaults to today)

    Returns a list of bundle dicts in the same order as *tickers*.
    Errors in individual tickers are caught and logged; they do not abort the batch.
    """
    run_date = run_date or date.today().isoformat()
    results  = []
    for ticker in tickers:
        try:
            bundle = ingest_ticker(ticker, run_date=run_date)
            results.append(bundle)
        except Exception as exc:
            logger.error("[ingest] watchlist: unexpected error for %s: %s", ticker, exc)
            results.append({"ticker": ticker.upper(), "run_date": run_date,
                            "errors": [str(exc)], "signals": {}})
    logger.info("[ingest] watchlist: processed %d tickers", len(results))
    return results
