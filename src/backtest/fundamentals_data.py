"""
src/backtest/fundamentals_data.py
──────────────────────────────────
Point-in-time fundamentals for the position-stream backtest.

Source: FMP /stable annual statements (free tier: 5 fiscal years), cached to
data/raw/fundamentals/ so the 250-calls/day budget is spent once.

Point-in-time rule: on decision date D, only reports with filingDate <= D
are visible. A report filed 2024-02-21 cannot inform a decision on
2024-02-20, even though its fiscal year ended in January.

Valuation uses the decision-day price (split-adjusted, from yfinance) × the
report's diluted share count (FMP restates share counts for splits, so the
two are on the same basis — checked against NVDA's 2024 10-for-1 split).

Every feature is a ratio or growth rate. No absolute dollar amounts reach the
model, which limits how recognisable a company is from its inputs.
"""

import json
import logging
import sys
from datetime import date
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.settings import DATA_RAW_DIR

logger = logging.getLogger(__name__)

FUNDAMENTALS_CACHE_DIR = Path(DATA_RAW_DIR) / "fundamentals"
_STATEMENTS = {"income": "income-statement", "balance": "balance-sheet-statement",
               "cashflow": "cash-flow-statement"}


def load_annual_statements(ticker: str, refresh: bool = False) -> dict[str, list[dict]]:
    """
    Return {'income', 'balance', 'cashflow'} annual statements (newest first).

    Raises ValueError if any statement is unavailable — a backtest must never
    fall back to mock fundamentals.
    """
    from src.data.fmp_collector import FMP_MAX_LIMIT, _statement

    path = FUNDAMENTALS_CACHE_DIR / f"{ticker.upper()}_annual.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    out: dict[str, list[dict]] = {}
    for key, endpoint in _STATEMENTS.items():
        rows = _statement(endpoint, ticker, FMP_MAX_LIMIT, period="annual")
        if not rows:
            raise ValueError(f"{ticker}: annual {endpoint} unavailable")
        out[key] = rows
    FUNDAMENTALS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def load_universe_fundamentals(tickers: list[str], refresh: bool = False) -> dict[str, dict]:
    """Load statements for every ticker; failures are logged and skipped."""
    out = {}
    for t in tickers:
        try:
            out[t.upper()] = load_annual_statements(t, refresh)
        except Exception as exc:
            logger.error("[fundamentals] %s skipped: %s", t, exc)
    return out


def _f(x: Any) -> Optional[float]:
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def _div(a: Any, b: Any) -> Optional[float]:
    a, b = _f(a), _f(b)
    return a / b if a is not None and b not in (None, 0.0) else None


def _r(x: Optional[float], digits: int = 2) -> Optional[float]:
    return None if x is None else round(x, digits)


def visible_reports(statements: dict[str, list[dict]], as_of: date) -> list[dict[str, dict]]:
    """
    Fiscal years whose income statement was filed on or before `as_of`,
    newest first, each joined with its balance sheet and cash flow by period end.
    """
    by_date = {k: {r.get("date"): r for r in statements.get(k) or []} for k in _STATEMENTS}
    years = []
    for inc in statements.get("income") or []:
        filed = (inc.get("filingDate") or "")[:10]
        if not filed or filed > as_of.isoformat():
            continue
        d = inc.get("date")
        years.append({"income": inc, "balance": by_date["balance"].get(d) or {},
                      "cashflow": by_date["cashflow"].get(d) or {}})
    return sorted(years, key=lambda y: y["income"]["date"], reverse=True)


def point_in_time_fundamentals(
    statements: dict[str, list[dict]],
    as_of: date,
    price: float,
) -> Optional[dict[str, Any]]:
    """
    Scale-free fundamental features as they could have been known on `as_of`.

    Returns None when fewer than two fiscal years are visible (growth needs a
    prior year). Keys mirror the live fundamental summary where possible.
    """
    years = visible_reports(statements, as_of)
    if len(years) < 2:
        return None
    cur, prev = years[0], years[1]
    inc, bal, cf = cur["income"], cur["balance"], cur["cashflow"]
    p_inc = prev["income"]

    rev, p_rev = _f(inc.get("revenue")), _f(p_inc.get("revenue"))
    gm, p_gm = _div(inc.get("grossProfit"), rev), _div(p_inc.get("grossProfit"), p_rev)
    shares = _f(inc.get("weightedAverageShsOutDil")) or _f(inc.get("weightedAverageShsOut"))
    mcap = price * shares if price and shares else None
    equity = _f(bal.get("totalStockholdersEquity"))
    ni = _f(inc.get("netIncome"))
    fcf = _f(cf.get("freeCashFlow"))
    filed = date.fromisoformat(inc["filingDate"][:10])

    return {
        "fiscal_years_visible": len(years),
        "months_since_filing": round((as_of - filed).days / 30.44, 1),
        "revenue_growth_pct": _r((rev / p_rev - 1) * 100) if rev and p_rev else None,
        "gross_margin_pct": _r(gm * 100) if gm is not None else None,
        "gross_margin_change_pp": _r((gm - p_gm) * 100) if gm is not None and p_gm is not None else None,
        "operating_margin_pct": _r((_div(inc.get("operatingIncome"), rev) or 0) * 100)
                                if _div(inc.get("operatingIncome"), rev) is not None else None,
        "net_margin_pct": _r(_div(ni, rev) * 100) if _div(ni, rev) is not None else None,
        "fcf_margin_pct": _r(_div(fcf, rev) * 100) if _div(fcf, rev) is not None else None,
        "fcf_yield_pct": _r(_div(fcf, mcap) * 100) if _div(fcf, mcap) is not None else None,
        "pe_ratio": _r(_div(mcap, ni), 1) if ni and ni > 0 and mcap else None,
        "ps_ratio": _r(_div(mcap, rev), 2) if mcap and rev else None,
        "debt_to_equity": _r(_div(bal.get("totalDebt"), equity), 3) if equity and equity > 0 else None,
        "negative_equity": bool(equity is not None and equity <= 0),
        "net_debt_to_revenue": _r(_div(bal.get("netDebt"), rev), 3),
        "roe_pct": _r(_div(ni, equity) * 100) if equity and equity > 0 and ni is not None else None,
    }
