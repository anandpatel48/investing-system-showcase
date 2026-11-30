"""
src/data/fmp_collector.py
──────────────────────────
Financial Modeling Prep (FMP) API collector.
Fetches income statements, balance sheets, cash-flow statements, and key ratios.
Falls back to deterministic mock data when FMP_API_KEY is absent.
"""

import logging
import hashlib
from typing import Optional

import requests

logger = logging.getLogger(__name__)

try:
    from config.settings import FMP_API_KEY
except Exception:
    FMP_API_KEY = ""

_FMP_BASE = "https://financialmodelingprep.com/stable"
FMP_MAX_LIMIT = 5   # free-tier cap on periods per request
_TIMEOUT  = 10


# ── Mock helpers ───────────────────────────────────────────────────────────

def _seed(ticker: str) -> float:
    return (int(hashlib.md5(ticker.encode()).hexdigest(), 16) % 10000) / 100.0


def _mock_income_statement(ticker: str) -> list[dict]:
    s = _seed(ticker)
    rev = 1e9 * (1 + s / 50)
    return [{
        "date":                 "2024-12-31",
        "symbol":               ticker.upper(),
        "revenue":              round(rev, 0),
        "grossProfit":          round(rev * (0.35 + s / 500), 0),
        "operatingIncome":      round(rev * (0.15 + s / 1000), 0),
        "netIncome":            round(rev * (0.10 + s / 1000), 0),
        "eps":                  round(2.0 + s / 20, 2),
        "epsDiluted":           round(1.9 + s / 20, 2),
        "grossProfitRatio":     round(0.35 + s / 500, 4),
        "operatingIncomeRatio": round(0.15 + s / 1000, 4),
        "netIncomeRatio":       round(0.10 + s / 1000, 4),
        "source":               "mock",
    }]


def _mock_balance_sheet(ticker: str) -> list[dict]:
    s = _seed(ticker)
    assets = 5e9 * (1 + s / 50)
    return [{
        "date":               "2024-12-31",
        "symbol":             ticker.upper(),
        "totalAssets":        round(assets, 0),
        "totalLiabilities":   round(assets * (0.40 + s / 500), 0),
        "totalStockholdersEquity": round(assets * (0.60 - s / 500), 0),
        "totalDebt":          round(assets * (0.20 + s / 500), 0),
        "cashAndCashEquivalents": round(assets * 0.10, 0),
        "source":             "mock",
    }]


def _mock_cash_flow(ticker: str) -> list[dict]:
    s = _seed(ticker)
    rev = 1e9 * (1 + s / 50)
    return [{
        "date":                    "2024-12-31",
        "symbol":                  ticker.upper(),
        "operatingCashFlow":       round(rev * (0.18 + s / 1000), 0),
        "capitalExpenditure":      round(-rev * (0.05 + s / 2000), 0),
        "freeCashFlow":            round(rev * (0.13 + s / 1000), 0),
        "dividendsPaid":           0.0,
        "source":                  "mock",
    }]


def _mock_key_ratios(ticker: str) -> list[dict]:
    s = _seed(ticker)
    return [{
        "date":                "2024-12-31",
        "symbol":              ticker.upper(),
        "peRatioTTM":          round(18.0 + s / 5, 2),
        "priceToBookRatioTTM": round(3.0 + s / 20, 2),
        "debtToEquityTTM":     round(0.4 + s / 100, 4),
        "currentRatioTTM":     round(1.8 + s / 50, 2),
        "returnOnEquityTTM":   round(0.15 + s / 200, 4),
        "returnOnAssetsTTM":   round(0.08 + s / 200, 4),
        "freeCashFlowYield":   round(0.04 + s / 500, 4),
        "revenueGrowthYOY":    round(0.10 + s / 200, 4),
        "grossMargin":         round(0.35 + s / 500, 4),
        "source":              "mock",
    }]


# ── Live fetchers ──────────────────────────────────────────────────────────
# FMP's /stable API. The older /api/v3 endpoints return 403 for accounts
# created after 2025-08-31. Free tier: up to 5 periods per statement request.

def _fmp_get(endpoint: str, params: dict = None) -> Optional[list]:
    """
    GET an FMP /stable endpoint. Returns the parsed JSON list, or None on any
    failure (missing key, HTTP error, premium-only parameter, error payload).
    """
    if not FMP_API_KEY:
        return None
    url = f"{_FMP_BASE}/{endpoint}"
    p   = {"apikey": FMP_API_KEY, **(params or {})}
    try:
        resp = requests.get(url, params=p, timeout=_TIMEOUT)
        if resp.status_code in (402, 403):
            logger.warning("[fmp] %s: not available on this plan (HTTP %s)", endpoint, resp.status_code)
            return None
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and "Error Message" in data:
            logger.warning("[fmp] API error: %s", data["Error Message"][:200])
            return None
        return data if isinstance(data, list) and data else None
    except Exception as exc:
        # Never log the URL: it carries the API key
        logger.warning("[fmp] %s request failed (%s)", endpoint, type(exc).__name__)
        return None


def _statement(endpoint: str, ticker: str, limit: int, period: str = "quarter") -> Optional[list]:
    return _fmp_get(endpoint, {"symbol": ticker.upper(), "period": period, "limit": min(limit, FMP_MAX_LIMIT)})


def get_income_statement(ticker: str, limit: int = FMP_MAX_LIMIT, period: str = "quarter") -> list[dict]:
    """
    Most recent income statements, newest first (5 quarters lets us compute
    year-over-year growth). Each row carries filingDate. Mock on failure.
    """
    data = _statement("income-statement", ticker, limit, period)
    if data:
        return data
    logger.warning("[fmp] %s: income statement unavailable — using mock", ticker)
    return _mock_income_statement(ticker)


def get_balance_sheet(ticker: str, limit: int = 1, period: str = "quarter") -> list[dict]:
    """Most recent balance sheets, newest first. Mock on failure."""
    data = _statement("balance-sheet-statement", ticker, limit, period)
    if data:
        return data
    logger.warning("[fmp] %s: balance sheet unavailable — using mock", ticker)
    return _mock_balance_sheet(ticker)


def get_cash_flow(ticker: str, limit: int = 4, period: str = "quarter") -> list[dict]:
    """Most recent cash-flow statements, newest first (4 quarters = TTM). Mock on failure."""
    data = _statement("cash-flow-statement", ticker, limit, period)
    if data:
        return data
    logger.warning("[fmp] %s: cash flow unavailable — using mock", ticker)
    return _mock_cash_flow(ticker)


def get_key_ratios(ticker: str) -> list[dict]:
    """TTM ratios and key metrics merged into one row (two /stable calls). Mock on failure."""
    ratios = _fmp_get("ratios-ttm", {"symbol": ticker.upper()})
    metrics = _fmp_get("key-metrics-ttm", {"symbol": ticker.upper()})
    if ratios or metrics:
        return [{**((metrics or [{}])[0]), **((ratios or [{}])[0])}]
    logger.warning("[fmp] %s: key ratios unavailable — using mock", ticker)
    return _mock_key_ratios(ticker)


def get_analyst_consensus(ticker: str) -> list[dict]:
    """Analyst rating counts and consensus label. Empty list on failure (no mock)."""
    return _fmp_get("grades-consensus", {"symbol": ticker.upper()}) or []


def get_all_fundamentals(ticker: str) -> dict:
    """
    Fetch income (5q), balance (1q), cash flow (4q), TTM ratios and analyst
    consensus. Returns a dict with keys: income, balance, cashflow, ratios, consensus.
    """
    return {
        "income":    get_income_statement(ticker),
        "balance":   get_balance_sheet(ticker),
        "cashflow":  get_cash_flow(ticker),
        "ratios":    get_key_ratios(ticker),
        "consensus": get_analyst_consensus(ticker),
    }


# ── Summary ────────────────────────────────────────────────────────────────

def _pct(x: Optional[float], digits: int = 2) -> Optional[float]:
    return None if x is None else round(float(x) * 100, digits)


def _ratio(a: Optional[float], b: Optional[float]) -> Optional[float]:
    try:
        return float(a) / float(b) if a is not None and b not in (None, 0) else None
    except (TypeError, ValueError):
        return None


def summarise_fundamentals(fund: dict) -> dict:
    """
    One flat dict with explicit units for the agents. Percent fields are in
    percent (23.4 = 23.4%), never fractions, so they match the agent rubric.

    Works for both /stable data and mock data; `source` says which.
    """
    inc  = fund.get("income") or []
    bal  = (fund.get("balance") or [{}])[0] or {}
    cf   = fund.get("cashflow") or []
    rat  = (fund.get("ratios") or [{}])[0] or {}
    cons = (fund.get("consensus") or [{}])[0] or {}
    latest = inc[0] if inc else {}
    is_mock = any(((fund.get(k) or [{}])[0] or {}).get("source") == "mock"
                  for k in ("income", "ratios", "cashflow"))

    # Year-over-year: latest quarter vs the same quarter a year earlier (needs 5 quarters)
    year_ago = inc[4] if len(inc) >= 5 else None
    rev_growth = _ratio(latest.get("revenue"), year_ago.get("revenue")) if year_ago else None
    gm_now = _ratio(latest.get("grossProfit"), latest.get("revenue"))
    gm_then = _ratio(year_ago.get("grossProfit"), year_ago.get("revenue")) if year_ago else None
    ttm_rev = sum(q.get("revenue") or 0 for q in inc[:4]) if len(inc) >= 4 else None
    ttm_fcf = sum(q.get("freeCashFlow") or 0 for q in cf[:4]) if len(cf) >= 4 else None
    market_cap = rat.get("marketCap")

    summary = {
        "source":               "mock" if is_mock else "fmp",
        "period_end":           latest.get("date"),
        "filing_date":          latest.get("filingDate"),
        "revenue_growth_pct":   _pct(rev_growth - 1) if rev_growth else None,
        "gross_margin_pct":     _pct(gm_now) if gm_now is not None else _pct(rat.get("grossProfitMarginTTM")),
        "gross_margin_change_pp": round((gm_now - gm_then) * 100, 2) if gm_now is not None and gm_then is not None else None,
        "operating_margin_pct": _pct(_ratio(latest.get("operatingIncome"), latest.get("revenue"))),
        "fcf_ttm":              ttm_fcf,
        "fcf_margin_pct":       _pct(_ratio(ttm_fcf, ttm_rev)),
        "fcf_yield_pct":        _pct(rat.get("freeCashFlowYieldTTM")) if rat.get("freeCashFlowYieldTTM") is not None
                                else _pct(_ratio(ttm_fcf, market_cap)),
        "debt_to_equity":       round(float(rat["debtToEquityRatioTTM"]), 3) if rat.get("debtToEquityRatioTTM") is not None
                                else (round(r, 3) if (r := _ratio(bal.get("totalDebt"), bal.get("totalStockholdersEquity"))) is not None else None),
        "net_debt":             bal.get("netDebt"),
        "pe_ratio":             rat.get("priceToEarningsRatioTTM"),
        "roe_pct":              _pct(rat.get("returnOnEquityTTM")),
        "analyst_consensus":    cons.get("consensus"),
        "analyst_counts":       {k: cons.get(k) for k in ("strongBuy", "buy", "hold", "sell", "strongSell")} if cons else None,
    }
    if is_mock:
        # Legacy mock rows use v3-style names and fractions
        summary.update({
            "revenue_growth_pct": _pct(rat.get("revenueGrowthYOY")),
            "gross_margin_pct":   _pct(rat.get("grossMargin")),
            "fcf_yield_pct":      _pct(rat.get("freeCashFlowYield")),
            "debt_to_equity":     rat.get("debtToEquityTTM"),
            "pe_ratio":           rat.get("peRatioTTM"),
            "roe_pct":            _pct(rat.get("returnOnEquityTTM")),
            "fcf_ttm":            (cf[0] if cf else {}).get("freeCashFlow"),
        })
    return summary
