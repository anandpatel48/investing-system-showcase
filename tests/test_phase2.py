"""
tests/test_phase2.py
─────────────────────
Phase 2 data-ingestion tests.
All tests run without real API keys — every collector must fall back to mock data.
Run with:  pytest tests/test_phase2.py -v
"""

import pytest
import sys
import importlib
from datetime import date
from pathlib import Path
from unittest.mock import patch, MagicMock

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ── Temp DB fixture (same pattern as phase 1) ─────────────────────────────

@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Redirect every test to a fresh temporary database."""
    db = tmp_path / "test.db"
    monkeypatch.setattr("config.settings.DB_PATH", db)
    import src.utils.database as dbmod
    importlib.reload(dbmod)
    dbmod.init_db()
    yield dbmod


# ── Price collector ────────────────────────────────────────────────────────

class TestPriceCollector:
    def test_mock_price_history_returns_dataframe(self):
        from src.data.price_collector import _mock_price_history
        df = _mock_price_history("AAPL", days=30)
        assert not df.empty
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert len(df) == 30

    def test_mock_price_history_is_deterministic(self):
        from src.data.price_collector import _mock_price_history
        df1 = _mock_price_history("TSLA", days=20)
        df2 = _mock_price_history("TSLA", days=20)
        assert (df1["Close"] == df2["Close"]).all()

    def test_mock_price_history_differs_by_ticker(self):
        from src.data.price_collector import _mock_price_history
        aapl = _mock_price_history("AAPL", days=10)["Close"].iloc[0]
        nvda = _mock_price_history("NVDA", days=10)["Close"].iloc[0]
        assert aapl != nvda

    def test_get_price_history_falls_back_to_mock_on_failure(self):
        """Force yfinance to raise so we exercise the mock fallback path."""
        with patch("yfinance.download", side_effect=Exception("network error")):
            from src.data import price_collector
            importlib.reload(price_collector)
            df = price_collector.get_price_history("AAPL", days=30)
        assert not df.empty
        assert "Close" in df.columns

    def test_mock_quote_has_required_keys(self):
        from src.data.price_collector import _mock_quote
        q = _mock_quote("MSFT")
        for key in ("ticker", "price", "volume", "52w_high", "52w_low", "source"):
            assert key in q
        assert q["source"] == "mock"
        assert q["price"] > 0

    def test_get_current_quote_falls_back_to_mock(self):
        with patch("yfinance.Ticker", side_effect=Exception("no connection")):
            from src.data import price_collector
            importlib.reload(price_collector)
            q = price_collector.get_current_quote("AAPL")
        assert q["price"] > 0

    def test_compute_relative_volume_uses_history(self):
        from src.data.price_collector import compute_relative_volume, _mock_price_history
        history = _mock_price_history("AMD", days=25)
        rv = compute_relative_volume("AMD", history=history)
        assert isinstance(rv, float)
        assert rv > 0


# ── FMP collector ──────────────────────────────────────────────────────────

class TestFMPCollector:
    def test_mock_income_statement_structure(self):
        from src.data.fmp_collector import _mock_income_statement
        data = _mock_income_statement("AAPL")
        assert isinstance(data, list)
        assert len(data) >= 1
        row = data[0]
        assert "revenue" in row
        assert "netIncome" in row
        assert row["source"] == "mock"

    def test_mock_key_ratios_structure(self):
        from src.data.fmp_collector import _mock_key_ratios
        ratios = _mock_key_ratios("NVDA")
        assert isinstance(ratios, list)
        row = ratios[0]
        assert "peRatioTTM" in row
        assert "grossMargin" in row

    def test_get_income_statement_returns_mock_without_key(self, monkeypatch):
        monkeypatch.setattr("src.data.fmp_collector.FMP_API_KEY", "")
        from src.data import fmp_collector
        importlib.reload(fmp_collector)
        data = fmp_collector.get_income_statement("TSLA")
        assert isinstance(data, list)
        assert len(data) >= 1

    def test_get_all_fundamentals_keys(self, monkeypatch):
        monkeypatch.setattr("src.data.fmp_collector.FMP_API_KEY", "")
        from src.data import fmp_collector
        importlib.reload(fmp_collector)
        result = fmp_collector.get_all_fundamentals("MSFT")
        for key in ("income", "balance", "cashflow", "ratios"):
            assert key in result
            assert isinstance(result[key], list)

    def test_mock_balance_sheet_structure(self):
        from src.data.fmp_collector import _mock_balance_sheet
        data = _mock_balance_sheet("AMZN")
        assert "totalAssets" in data[0]
        assert "totalDebt" in data[0]


# ── News collector ─────────────────────────────────────────────────────────

class TestNewsCollector:
    def test_mock_articles_count(self):
        from src.data.news_collector import _mock_articles
        arts = _mock_articles("AAPL", count=5)
        assert len(arts) == 5

    def test_mock_articles_structure(self):
        from src.data.news_collector import _mock_articles
        art = _mock_articles("NVDA", count=1)[0]
        for key in ("title", "url", "source", "published_at", "mock"):
            assert key in art
        assert art["mock"] is True

    def test_mock_articles_are_deterministic(self):
        from src.data.news_collector import _mock_articles
        a1 = _mock_articles("TSLA", count=3)
        a2 = _mock_articles("TSLA", count=3)
        assert [a["title"] for a in a1] == [a["title"] for a in a2]

    def test_get_news_articles_falls_back_without_key(self, monkeypatch):
        monkeypatch.setattr("src.data.news_collector.NEWS_API_KEY", "")
        from src.data import news_collector
        importlib.reload(news_collector)
        arts = news_collector.get_news_articles("AAPL")
        assert isinstance(arts, list)
        assert len(arts) > 0

    def test_get_news_articles_falls_back_on_request_error(self, monkeypatch):
        monkeypatch.setattr("src.data.news_collector.NEWS_API_KEY", "fake_key")
        with patch("requests.get", side_effect=Exception("timeout")):
            from src.data import news_collector
            importlib.reload(news_collector)
            arts = news_collector.get_news_articles("AAPL")
        assert isinstance(arts, list)


# ── Reddit collector ───────────────────────────────────────────────────────

class TestRedditCollector:
    def test_mock_posts_structure(self):
        from src.data.reddit_collector import _mock_posts
        posts = _mock_posts("AAPL", count=3)
        assert len(posts) == 3
        for p in posts:
            assert "title" in p
            assert "score" in p
            assert p["mock"] is True

    def test_mock_posts_are_deterministic(self):
        from src.data.reddit_collector import _mock_posts
        p1 = _mock_posts("AMD", count=4)
        p2 = _mock_posts("AMD", count=4)
        assert [p["title"] for p in p1] == [p["title"] for p in p2]

    def test_get_reddit_mentions_falls_back_without_credentials(self, monkeypatch):
        monkeypatch.setattr("src.data.reddit_collector.REDDIT_CLIENT_ID", "")
        monkeypatch.setattr("src.data.reddit_collector.REDDIT_CLIENT_SECRET", "")
        from src.data import reddit_collector
        importlib.reload(reddit_collector)
        posts = reddit_collector.get_reddit_mentions("NVDA")
        assert isinstance(posts, list)
        assert len(posts) > 0

    def test_post_mentions_ticker_filter(self):
        from src.data.reddit_collector import _post_mentions_ticker
        assert _post_mentions_ticker("AAPL earnings beat today", "", "AAPL")
        assert not _post_mentions_ticker("Nothing about any stock", "", "AAPL")
        # "AAPLS" should not match — but "AAPL" alone should
        assert not _post_mentions_ticker("AAPLS is not a valid ticker symbol", "", "AAPL")
        assert _post_mentions_ticker("body mention", "AAPL is up today", "AAPL")

    def test_get_mention_velocity_structure(self):
        from src.data.reddit_collector import get_mention_velocity, _mock_posts
        posts    = _mock_posts("TSLA", count=5)
        velocity = get_mention_velocity("TSLA", posts=posts)
        assert "count" in velocity
        assert "recent_count" in velocity
        assert "velocity_label" in velocity


# ── EDGAR collector ────────────────────────────────────────────────────────

class TestEdgarCollector:
    def test_mock_insider_trades_structure(self):
        from src.data.edgar_collector import _mock_insider_trades
        trades = _mock_insider_trades("AAPL")
        assert isinstance(trades, list)
        assert len(trades) > 0
        for t in trades:
            assert "transaction_type" in t
            assert t["transaction_type"] in ("P", "S", "A")
            assert t["source"] == "mock"

    def test_mock_insider_trades_are_deterministic(self):
        from src.data.edgar_collector import _mock_insider_trades
        t1 = _mock_insider_trades("MSFT")
        t2 = _mock_insider_trades("MSFT")
        assert [t["insider_name"] for t in t1] == [t["insider_name"] for t in t2]

    def test_get_insider_trades_falls_back_on_failure(self, monkeypatch):
        with patch("requests.get", side_effect=Exception("network error")):
            from src.data import edgar_collector
            importlib.reload(edgar_collector)
            trades = edgar_collector.get_insider_trades("AAPL")
        assert isinstance(trades, list)
        assert len(trades) > 0

    def test_summarise_insider_activity(self):
        from src.data.edgar_collector import summarise_insider_activity
        trades = [
            {"transaction_type": "P", "shares": 1000, "price_per_share": 100.0},
            {"transaction_type": "P", "shares": 500,  "price_per_share": 102.0},
            {"transaction_type": "S", "shares": 200,  "price_per_share": 110.0},
        ]
        s = summarise_insider_activity(trades)
        assert s["buy_count"]  == 2
        assert s["sell_count"] == 1
        assert s["net_shares"] == 1300

    def test_summarise_insider_activity_empty(self):
        from src.data.edgar_collector import summarise_insider_activity
        s = summarise_insider_activity([])
        assert s["buy_count"] == 0


# ── Options collector ──────────────────────────────────────────────────────

class TestOptionsCollector:
    def test_mock_options_flow_structure(self):
        from src.data.options_collector import _mock_options_flow
        flow = _mock_options_flow("AAPL", count=5)
        assert len(flow) == 5
        for f in flow:
            assert "contract_type" in f
            assert f["contract_type"] in ("call", "put")
            assert f["source"] == "mock"

    def test_mock_options_flow_is_deterministic(self):
        from src.data.options_collector import _mock_options_flow
        f1 = _mock_options_flow("NVDA", count=3)
        f2 = _mock_options_flow("NVDA", count=3)
        assert [f["strike"] for f in f1] == [f["strike"] for f in f2]

    def test_get_options_flow_falls_back_without_key(self, monkeypatch):
        monkeypatch.setattr("src.data.options_collector.UNUSUAL_WHALES_KEY", "")
        from src.data import options_collector
        importlib.reload(options_collector)
        flow = options_collector.get_options_flow("TSLA")
        assert isinstance(flow, list)
        assert len(flow) > 0

    def test_get_put_call_ratio_falls_back_without_key(self, monkeypatch):
        monkeypatch.setattr("src.data.options_collector.UNUSUAL_WHALES_KEY", "")
        from src.data import options_collector
        importlib.reload(options_collector)
        pcr = options_collector.get_put_call_ratio("AAPL")
        assert "put_call_ratio" in pcr
        assert pcr["put_call_ratio"] > 0

    def test_summarise_options_flow(self):
        from src.data.options_collector import summarise_options_flow
        flow = [
            {"contract_type": "call", "premium": 10000, "unusual_score": 8.0},
            {"contract_type": "call", "premium":  5000, "unusual_score": 6.0},
            {"contract_type": "put",  "premium":  3000, "unusual_score": 5.0},
        ]
        s = summarise_options_flow(flow)
        assert s["call_count"]         == 2
        assert s["put_count"]          == 1
        assert s["unusual_call_count"] == 1
        assert abs(s["bullish_pct"] - 2/3) < 0.01

    def test_summarise_options_flow_empty(self):
        from src.data.options_collector import summarise_options_flow
        s = summarise_options_flow([])
        assert s["call_count"] == 0


# ── Ingestion pipeline ─────────────────────────────────────────────────────

class TestIngestionPipeline:
    def test_ingest_ticker_returns_bundle(self):
        """Full end-to-end ingest with all mocks active (no real API keys)."""
        from src.data.ingestion_pipeline import ingest_ticker
        bundle = ingest_ticker("AAPL", store_signals=False)
        assert bundle["ticker"] == "AAPL"
        assert "signals" in bundle
        assert "quote" in bundle

    def test_ingest_ticker_signals_keys(self):
        from src.data.ingestion_pipeline import ingest_ticker
        bundle = ingest_ticker("NVDA", store_signals=False)
        sigs = bundle["signals"]
        for key in ("rsi_14", "rel_volume", "setup_type"):
            assert key in sigs

    def test_ingest_ticker_no_crashes_on_bad_ticker(self):
        """Even a nonsense ticker should complete without raising."""
        with patch("yfinance.download", side_effect=Exception("bad ticker")):
            from src.data.ingestion_pipeline import ingest_ticker
            bundle = ingest_ticker("XXXXFAKE", store_signals=False)
        assert "errors" in bundle

    def test_ingest_ticker_stores_signals_to_db(self, temp_db):
        """With store_signals=True, a signals row should be written to the DB."""
        from src.data.ingestion_pipeline import ingest_ticker
        ingest_ticker("MSFT", run_date=date.today().isoformat(), store_signals=True)
        with temp_db.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM signals WHERE ticker = 'MSFT' LIMIT 1"
            ).fetchone()
        assert row is not None

    def test_ingest_watchlist_returns_all_results(self):
        from src.data.ingestion_pipeline import ingest_watchlist
        tickers = ["AAPL", "MSFT", "NVDA"]
        results = ingest_watchlist(tickers, run_date=date.today().isoformat())
        assert len(results) == 3
        symbols = [r["ticker"] for r in results]
        for t in tickers:
            assert t in symbols

    def test_ingest_watchlist_handles_individual_error(self):
        """A per-ticker exception should not abort the whole watchlist."""
        from src.data.ingestion_pipeline import ingest_watchlist
        with patch(
            "src.data.ingestion_pipeline.ingest_ticker",
            side_effect=[Exception("boom"), {"ticker": "MSFT", "signals": {}, "errors": []}],
        ):
            results = ingest_watchlist(["AAPL", "MSFT"])
        assert len(results) == 2
        assert results[0]["errors"]  # first one has error
        assert results[1]["ticker"] == "MSFT"

    def test_setup_type_classification(self):
        from src.data.ingestion_pipeline import _derive_setup_type
        # price > ema20*1.02 and ema20 > ema200 → breakout
        assert _derive_setup_type(110, 100, 90, 60)  == "breakout"
        # price < ema20*0.97 AND price < ema200 → breakdown
        assert _derive_setup_type(60, 95, 70, 30)    == "breakdown"
        # price near ema20 and price > ema200 → pullback
        assert _derive_setup_type(100, 100, 90, 50)  == "pullback"

    def test_rsi_computation(self):
        import pandas as pd
        import numpy as np
        from src.data.ingestion_pipeline import _compute_rsi
        # Rising prices → RSI should be high
        closes = pd.Series([100.0 + i for i in range(30)])
        rsi = _compute_rsi(closes)
        assert rsi > 70, f"Expected high RSI for steadily rising prices, got {rsi}"

    def test_macd_histogram_returns_float(self):
        import pandas as pd
        from src.data.ingestion_pipeline import _compute_macd_histogram
        closes = pd.Series([float(x) for x in range(1, 50)])
        result = _compute_macd_histogram(closes)
        assert isinstance(result, float)


# ── Stocktwits collector (replaces Reddit) ─────────────────────────────────

def _st_payload(n: int = 4, minutes_apart: int = 30) -> dict:
    from datetime import datetime, timedelta, timezone
    now = datetime(2026, 11, 17, 20, 0, tzinfo=timezone.utc)
    tags = [{"basic": "Bullish"}, {"basic": "Bearish"}, None, {"basic": "Bullish"}]
    return {
        "symbol": {"watchlist_count": 1234},
        "messages": [{
            "id": i, "body": f"$NVDA msg {i}",
            "created_at": (now - timedelta(minutes=minutes_apart * i)).isoformat().replace("+00:00", "Z"),
            "entities": {"sentiment": tags[i % 4]},
            "likes": {"total": i}, "user": {"followers": 10 * i},
        } for i in range(n)],
    }


class TestStocktwitsCollector:
    def test_parses_live_shape(self, monkeypatch):
        from unittest.mock import MagicMock
        from src.data import stocktwits_collector as st
        resp = MagicMock()
        resp.json.return_value = _st_payload()
        monkeypatch.setattr("requests.get", lambda *a, **k: resp)
        msgs, meta = st.get_stocktwits_messages("nvda")
        assert meta == {"watchlist_count": 1234, "source": "stocktwits"}
        assert [m["sentiment"] for m in msgs] == ["Bullish", "Bearish", None, "Bullish"]
        assert msgs[3]["likes"] == 3 and msgs[3]["user_followers"] == 30 and not msgs[0]["mock"]

    def test_falls_back_to_flagged_mock_on_error(self, monkeypatch):
        from src.data import stocktwits_collector as st
        def boom(*a, **k):
            raise ConnectionError("blocked")
        monkeypatch.setattr("requests.get", boom)
        msgs, meta = st.get_stocktwits_messages("NVDA")
        assert meta["source"] == "mock" and msgs and all(m["mock"] for m in msgs)

    def test_summary_ratio_and_rate(self):
        from src.data.stocktwits_collector import _parse_message, summarise_social
        msgs = [_parse_message(m) for m in _st_payload(4, minutes_apart=30)["messages"]]
        s = summarise_social(msgs, {"source": "stocktwits", "watchlist_count": 1})
        assert (s["bullish"], s["bearish"], s["tagged"]) == (2, 1, 3)
        assert s["bull_ratio"] == pytest.approx(0.667, abs=1e-3)
        assert s["msgs_per_hour"] == pytest.approx(2.0)          # 3 gaps over 1.5h
        assert s["spike_ratio"] is None and "baseline" in s["velocity_label"]

    def test_spike_needs_enough_baseline(self):
        from src.data.stocktwits_collector import _parse_message, summarise_social
        msgs = [_parse_message(m) for m in _st_payload(4, minutes_apart=30)["messages"]]
        assert summarise_social(msgs, baseline_rates=[1.0] * 4)["spike_ratio"] is None
        s = summarise_social(msgs, baseline_rates=[0.5, 1.0, 1.0, 1.0, 2.0])
        assert s["spike_ratio"] == pytest.approx(2.0) and s["velocity_label"] == "spiking"

    def test_empty_messages(self):
        from src.data.stocktwits_collector import summarise_social
        s = summarise_social([])
        assert s["count"] == 0 and s["bull_ratio"] is None and s["msgs_per_hour"] is None

    def test_migration_adds_social_columns_to_old_db(self, temp_db, tmp_path, monkeypatch):
        import sqlite3
        old = tmp_path / "old.db"
        con = sqlite3.connect(old)
        con.execute("CREATE TABLE signals (id INTEGER PRIMARY KEY, ticker TEXT, run_date TEXT)")
        con.commit(); con.close()
        monkeypatch.setattr("config.settings.DB_PATH", old)
        importlib.reload(temp_db)
        temp_db.init_db()
        cols = {r[1] for r in sqlite3.connect(old).execute("PRAGMA table_info(signals)")}
        assert {"social_msgs_per_hour", "social_bull_ratio", "social_spike_ratio"} <= cols

    def test_rate_history_feeds_baseline(self, temp_db):
        from datetime import date
        temp_db.upsert_ticker("NVDA")
        for i, rate in enumerate([1.0, 2.0, 3.0]):
            temp_db.insert_signals("NVDA", date.today().isoformat(), {"social_msgs_per_hour": rate})
        temp_db.insert_signals("NVDA", date.today().isoformat(), {"social_msgs_per_hour": None})
        assert temp_db.get_social_rate_history("nvda") == [1.0, 2.0, 3.0]

    def test_mock_social_never_stored_as_signal(self, temp_db, monkeypatch):
        from src.data import ingestion_pipeline as ip
        monkeypatch.setattr(ip, "get_stocktwits_messages",
                            lambda t: ([{"created_at": None, "sentiment": "Bullish", "mock": True}], {"source": "mock"}))
        bundle = ip.ingest_ticker("ZZZZ")
        assert bundle["social_summary"]["source"] == "mock"
        assert bundle["signals"]["social_msgs_per_hour"] is None and bundle["signals"]["social_bull_ratio"] is None


# ── FMP /stable migration ──────────────────────────────────────────────────

def _q(date, rev, gp, op=None, filed=None):
    return {"date": date, "filingDate": filed or date, "revenue": rev, "grossProfit": gp,
            "operatingIncome": op if op is not None else rev * 0.3, "netIncome": rev * 0.2, "eps": 1.0}


class TestFMPStable:
    fund = {
        "income": [_q("2026-09-30", 150.0, 90.0), _q("2026-06-30", 140.0, 80.0), _q("2026-03-31", 130.0, 70.0),
                   _q("2025-12-31", 120.0, 65.0), _q("2025-09-30", 100.0, 50.0)],
        "cashflow": [{"freeCashFlow": 10.0}] * 4,
        "balance": [{"totalDebt": 50.0, "totalStockholdersEquity": 100.0, "netDebt": 20.0}],
        "ratios": [{"freeCashFlowYieldTTM": 0.031, "priceToEarningsRatioTTM": 30.0,
                    "returnOnEquityTTM": 0.25, "marketCap": 1000.0}],
        "consensus": [{"consensus": "Buy", "strongBuy": 1, "buy": 5, "hold": 2, "sell": 0, "strongSell": 0}],
    }

    def test_summary_units_are_percent(self):
        from src.data.fmp_collector import summarise_fundamentals
        s = summarise_fundamentals(self.fund)
        assert s["source"] == "fmp"
        assert s["revenue_growth_pct"] == pytest.approx(50.0)          # 150 vs 100 a year ago
        assert s["gross_margin_pct"] == pytest.approx(60.0)
        assert s["gross_margin_change_pp"] == pytest.approx(10.0)      # 60% vs 50%
        assert s["fcf_margin_pct"] == pytest.approx(40 / 540 * 100, abs=0.01)
        assert s["fcf_yield_pct"] == pytest.approx(3.1)
        assert s["debt_to_equity"] == 0.5                               # from balance sheet fallback
        assert s["roe_pct"] == 25.0 and s["analyst_consensus"] == "Buy"

    def test_summary_without_year_ago_quarter(self):
        from src.data.fmp_collector import summarise_fundamentals
        s = summarise_fundamentals({**self.fund, "income": self.fund["income"][:2]})
        assert s["revenue_growth_pct"] is None and s["gross_margin_change_pp"] is None

    def test_mock_summary_flagged_and_in_percent(self, monkeypatch):
        monkeypatch.setattr("src.data.fmp_collector.FMP_API_KEY", "")
        from src.data.fmp_collector import get_all_fundamentals, summarise_fundamentals
        s = summarise_fundamentals(get_all_fundamentals("MSFT"))
        assert s["source"] == "mock" and s["gross_margin_pct"] > 1   # percent, not a fraction

    @pytest.mark.parametrize("status", [402, 403])
    def test_plan_limited_endpoint_returns_none(self, monkeypatch, status):
        from unittest.mock import MagicMock
        from src.data import fmp_collector
        monkeypatch.setattr(fmp_collector, "FMP_API_KEY", "k")
        resp = MagicMock(status_code=status)
        monkeypatch.setattr(fmp_collector.requests, "get", lambda *a, **k: resp)
        assert fmp_collector._fmp_get("ratios", {"symbol": "X"}) is None

    def test_request_errors_never_log_the_key(self, monkeypatch, caplog):
        from src.data import fmp_collector
        monkeypatch.setattr(fmp_collector, "FMP_API_KEY", "SECRETKEY123")
        def boom(*a, **k):
            raise ConnectionError("https://x/stable/y?apikey=SECRETKEY123")
        monkeypatch.setattr(fmp_collector.requests, "get", boom)
        assert fmp_collector._fmp_get("y") is None
        assert "SECRETKEY123" not in caplog.text

    def test_uses_stable_base_and_symbol_param(self, monkeypatch):
        from unittest.mock import MagicMock
        from src.data import fmp_collector
        monkeypatch.setattr(fmp_collector, "FMP_API_KEY", "k")
        seen = {}
        def fake(url, params, timeout):
            seen.update(url=url, params=params)
            return MagicMock(status_code=200, json=lambda: [{"revenue": 1}], raise_for_status=lambda: None)
        monkeypatch.setattr(fmp_collector.requests, "get", fake)
        fmp_collector.get_income_statement("nvda", limit=50)
        assert seen["url"].endswith("/stable/income-statement")
        assert seen["params"]["symbol"] == "NVDA" and seen["params"]["limit"] == 5   # free-tier clamp

    def test_engine_passes_balance_sheet_to_agent(self):
        from src.scoring.engine import _build_fundamentals_input
        out = _build_fundamentals_input({"fundamentals": self.fund, "fundamental_summary": {"x": 1}})
        assert out["balance_sheet"]["totalDebt"] == 50.0
        assert len(out["quarters"]) == 5 and out["quarters"][0]["revenue"] == 150.0


class TestHttpLoggersQuiet:
    def test_quiet_http_loggers(self):
        import logging
        from src.utils.logger import quiet_http_loggers
        quiet_http_loggers()
        assert logging.getLogger("urllib3").getEffectiveLevel() >= logging.WARNING
