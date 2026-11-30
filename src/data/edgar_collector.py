"""
src/data/edgar_collector.py
─────────────────────────────
Fetches Form 4 insider trades from SEC EDGAR (no API key required).
Falls back to deterministic synthetic data when the network is unavailable.
"""

import logging
import hashlib
import time
from datetime import datetime, timedelta
from typing import Optional

import requests

logger = logging.getLogger(__name__)

_EDGAR_CIK_URL    = "https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&dateRange=custom&startdt={start}&enddt={end}&forms=4"
_EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&forms=4"
_EDGAR_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
_EDGAR_HEADERS     = {"User-Agent": "InvestingSystem research@example.com"}
_TIMEOUT           = 15


# ── Mock helpers ───────────────────────────────────────────────────────────

def _seed(ticker: str) -> int:
    return int(hashlib.md5(ticker.encode()).hexdigest(), 16) % 100


def _mock_insider_trades(ticker: str, days_back: int = 90) -> list[dict]:
    """Return deterministic synthetic Form 4 trades seeded by ticker."""
    s     = _seed(ticker)
    buys  = (s % 4) + 1
    sells = (s % 3)
    trades = []
    base_price = 50.0 + s
    for i in range(buys):
        trades.append({
            "ticker":          ticker.upper(),
            "filing_date":     (datetime.utcnow() - timedelta(days=i * 7 + 3)).strftime("%Y-%m-%d"),
            "transaction_date": (datetime.utcnow() - timedelta(days=i * 7 + 5)).strftime("%Y-%m-%d"),
            "insider_name":    f"Mock Insider {chr(65 + i)}",
            "insider_title":   ["CEO", "CFO", "Director", "VP"][i % 4],
            "transaction_type": "P",   # Purchase
            "shares":          int(1000 + s * 10 * (i + 1)),
            "price_per_share": round(base_price * (1 - 0.02 * i), 2),
            "total_value":     round(base_price * (1000 + s * 10 * (i + 1)), 2),
            "shares_owned_after": int(10000 + s * 100),
            "form_type":       "4",
            "source":          "mock",
        })
    for j in range(sells):
        trades.append({
            "ticker":          ticker.upper(),
            "filing_date":     (datetime.utcnow() - timedelta(days=j * 14 + 10)).strftime("%Y-%m-%d"),
            "transaction_date": (datetime.utcnow() - timedelta(days=j * 14 + 12)).strftime("%Y-%m-%d"),
            "insider_name":    f"Mock Seller {chr(65 + j)}",
            "insider_title":   ["CTO", "COO"][j % 2],
            "transaction_type": "S",   # Sale
            "shares":          int(500 + s * 5 * (j + 1)),
            "price_per_share": round(base_price * (1 + 0.05 * j), 2),
            "total_value":     round(base_price * (500 + s * 5 * (j + 1)), 2),
            "shares_owned_after": int(8000 + s * 80),
            "form_type":       "4",
            "source":          "mock",
        })
    return trades


# ── Live fetchers ──────────────────────────────────────────────────────────

def _get_cik(ticker: str) -> Optional[str]:
    """
    Look up the SEC CIK number for *ticker* using the EDGAR company search API.

    Returns a zero-padded 10-digit CIK string, or None on failure.
    """
    try:
        url  = f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker.upper()}%22&forms=4"
        url2 = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&company={ticker.upper()}&type=4&dateb=&owner=include&count=1&search_text=&action=getcompany&output=atom"
        # Use the EDGAR company tickers JSON (no rate limit, public)
        resp = requests.get(
            "https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&forms=4".format(ticker=ticker),
            headers=_EDGAR_HEADERS, timeout=_TIMEOUT,
        )
        # Prefer the company_tickers.json which is a static file
        r2 = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=_EDGAR_HEADERS, timeout=_TIMEOUT,
        )
        r2.raise_for_status()
        data = r2.json()
        for entry in data.values():
            if entry.get("ticker", "").upper() == ticker.upper():
                return str(entry["cik_str"]).zfill(10)
        return None
    except Exception as exc:
        logger.debug("[edgar] CIK lookup failed for %s: %s", ticker, exc)
        return None


def _parse_form4_filing(filing: dict, ticker: str) -> Optional[dict]:
    """
    Parse a single Form 4 filing dict from the EDGAR submissions JSON.

    Returns a normalised trade dict or None if the filing is not a valid transaction.
    """
    try:
        tx_type = filing.get("transactionCode", "")
        if tx_type not in ("P", "S", "A"):  # Purchase, Sale, Award
            return None
        return {
            "ticker":           ticker.upper(),
            "filing_date":      filing.get("filedAt", "")[:10],
            "transaction_date": filing.get("transactionDate", "")[:10],
            "insider_name":     filing.get("reportingName", "Unknown"),
            "insider_title":    filing.get("officerTitle", ""),
            "transaction_type": tx_type,
            "shares":           float(filing.get("transactionShares", 0) or 0),
            "price_per_share":  float(filing.get("transactionPricePerShare", 0) or 0),
            "total_value":      float(filing.get("transactionAcquiredDisposedCode", 0) or 0),
            "shares_owned_after": float(filing.get("sharesOwnedFollowingTransaction", 0) or 0),
            "form_type":        "4",
            "source":           "edgar",
        }
    except Exception:
        return None


def get_insider_trades(ticker: str, days_back: int = 90) -> list[dict]:
    """
    Fetch recent Form 4 insider trades for *ticker* from SEC EDGAR.

    No API key required — uses the public EDGAR REST API.

    Parameters
    ----------
    ticker    : Stock symbol, e.g. "AAPL"
    days_back : How many days of history to fetch (default 90)

    Returns a list of trade dicts with keys:
        ticker, filing_date, transaction_date, insider_name, insider_title,
        transaction_type (P/S/A), shares, price_per_share, total_value,
        shares_owned_after, form_type, source.
    Falls back to mock data on network failure.
    """
    try:
        cik = _get_cik(ticker)
        if not cik:
            raise ValueError(f"CIK not found for {ticker}")

        # Rate-limit: be a polite EDGAR citizen
        time.sleep(0.15)

        url  = _EDGAR_SUBMISSIONS.format(cik=int(cik))
        resp = requests.get(url, headers=_EDGAR_HEADERS, timeout=_TIMEOUT)
        resp.raise_for_status()
        sub  = resp.json()

        filings = sub.get("filings", {}).get("recent", {})
        forms   = filings.get("form", [])
        dates   = filings.get("filingDate", [])
        accnums = filings.get("accessionNumber", [])

        cutoff = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        trades = []

        for i, (form, date, acc) in enumerate(zip(forms, dates, accnums)):
            if form != "4":
                continue
            if date < cutoff:
                continue
            # Fetch individual filing for transaction detail
            acc_clean = acc.replace("-", "")
            try:
                time.sleep(0.1)
                filing_url = f"https://data.sec.gov/Archives/edgar/data/{int(cik)}/{acc_clean}/{acc}-index.json"
                fr = requests.get(filing_url, headers=_EDGAR_HEADERS, timeout=_TIMEOUT)
                if fr.status_code != 200:
                    continue
                fdata = fr.json()
                parsed = _parse_form4_filing({"filedAt": date, **fdata}, ticker)
                if parsed:
                    trades.append(parsed)
                if len(trades) >= 20:   # cap to avoid excessive requests
                    break
            except Exception as exc:
                logger.debug("[edgar] filing parse failed: %s", exc)
                continue

        logger.debug("[edgar] %s: %d Form 4 trades fetched (CIK %s)", ticker, len(trades), cik)
        if not trades:
            raise ValueError("No trades parsed from EDGAR")
        return trades

    except Exception as exc:
        logger.warning("[edgar] %s: EDGAR fetch failed (%s) — using mock", ticker, exc)
        return _mock_insider_trades(ticker, days_back)


def summarise_insider_activity(trades: list[dict]) -> dict:
    """
    Summarise a list of insider trades into buy/sell counts and net shares.

    Parameters
    ----------
    trades : List of trade dicts as returned by get_insider_trades()

    Returns a dict with keys: buy_count, sell_count, net_shares, buy_value, sell_value.
    """
    try:
        buys  = [t for t in trades if t.get("transaction_type") == "P"]
        sells = [t for t in trades if t.get("transaction_type") == "S"]
        return {
            "buy_count":   len(buys),
            "sell_count":  len(sells),
            "net_shares":  sum(t.get("shares", 0) for t in buys) - sum(t.get("shares", 0) for t in sells),
            "buy_value":   sum(t.get("shares", 0) * t.get("price_per_share", 0) for t in buys),
            "sell_value":  sum(t.get("shares", 0) * t.get("price_per_share", 0) for t in sells),
        }
    except Exception as exc:
        logger.warning("[edgar] summarise failed (%s)", exc)
        return {"buy_count": 0, "sell_count": 0, "net_shares": 0, "buy_value": 0, "sell_value": 0}
