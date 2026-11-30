"""
tests/test_phase1.py
─────────────────────
Phase 1 smoke tests.
Run with:  pytest tests/test_phase1.py -v
"""

import pytest
import os
import json
import tempfile
from datetime import date
from pathlib import Path
from unittest.mock import patch


# ── Point DB at a temp file for tests ─────────────────────────────────────
@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Redirect every test to a fresh in-memory-ish temp database."""
    db = tmp_path / "test.db"
    monkeypatch.setattr("config.settings.DB_PATH", db)
    # Re-import database so it picks up the patched path
    import importlib
    import src.utils.database as dbmod
    importlib.reload(dbmod)
    dbmod.init_db()
    yield dbmod


# ── Config ─────────────────────────────────────────────────────────────────

class TestConfig:
    def test_weights_sum_to_one(self):
        from config.settings import POSITION_WEIGHTS, SWING_WEIGHTS
        assert abs(sum(POSITION_WEIGHTS.values()) - 1.0) < 1e-9
        assert abs(sum(SWING_WEIGHTS.values()) - 1.0) < 1e-9

    def test_gates_are_reasonable(self):
        from config.settings import POSITION_SCORE_GATE, SWING_SCORE_GATE
        assert 5.0 <= POSITION_SCORE_GATE <= 10.0
        assert 5.0 <= SWING_SCORE_GATE <= 10.0

    def test_stop_losses_are_positive(self):
        from config.settings import POSITION_STOP_LOSS_PCT, SWING_STOP_LOSS_PCT
        assert 0 < POSITION_STOP_LOSS_PCT < 1
        assert 0 < SWING_STOP_LOSS_PCT < 1

    def test_validate_config_returns_list(self):
        from config.settings import validate_config
        result = validate_config()
        assert isinstance(result, list)


# ── Tickers ────────────────────────────────────────────────────────────────

class TestTickers:
    def test_upsert_and_retrieve(self, temp_db):
        temp_db.upsert_ticker("AAPL", "Apple Inc.", "Technology", 3e12)
        tickers = temp_db.get_active_tickers()
        assert "AAPL" in tickers

    def test_upsert_is_idempotent(self, temp_db):
        temp_db.upsert_ticker("MSFT", "Microsoft", "Technology")
        temp_db.upsert_ticker("MSFT", "Microsoft Corp", "Technology")  # update
        tickers = temp_db.get_active_tickers()
        assert tickers.count("MSFT") == 1

    def test_symbol_uppercased(self, temp_db):
        temp_db.upsert_ticker("nvda")
        assert "NVDA" in temp_db.get_active_tickers()


# ── Positions ──────────────────────────────────────────────────────────────

class TestPositions:
    def _make_position(self, db, ticker="TSLA", stream="position", entry_score_detail=None):
        db.upsert_ticker(ticker)
        return db.insert_position(
            ticker=ticker,
            stream=stream,
            entry_date=date.today().isoformat(),
            entry_price=200.00,
            stop_loss=176.00,
            target_1=240.00,
            entry_score=7.5,
            thesis="Test thesis",
            entry_score_detail=entry_score_detail or {"fundamentals": 8.0, "sentiment": 7.0},
        )

    def test_insert_and_retrieve(self, temp_db):
        pos_id = self._make_position(temp_db)
        assert isinstance(pos_id, int)
        assert pos_id > 0

    def test_open_positions_query(self, temp_db):
        self._make_position(temp_db, "AAPL", "position")
        self._make_position(temp_db, "AMD",  "swing")
        all_open   = temp_db.get_open_positions()
        pos_only   = temp_db.get_open_positions(stream="position")
        swing_only = temp_db.get_open_positions(stream="swing")
        assert len(all_open) == 2
        assert len(pos_only) == 1
        assert len(swing_only) == 1

    def test_close_position(self, temp_db):
        pos_id = self._make_position(temp_db)
        temp_db.close_position(pos_id, date.today().isoformat(), 240.00, "target_1")
        open_pos = temp_db.get_open_positions()
        assert len(open_pos) == 0

    def test_score_detail_roundtrips_as_json(self, temp_db):
        detail = {"fundamentals": 8.5, "macro": 7.0, "ownership": 7.5, "sentiment": 8.0}
        pos_id = self._make_position(temp_db, entry_score_detail=detail)
        with temp_db.get_connection() as conn:
            row = conn.execute(
                "SELECT entry_score_detail FROM positions WHERE id = ?", (pos_id,)
            ).fetchone()
        parsed = json.loads(row["entry_score_detail"])
        assert parsed["fundamentals"] == 8.5


# ── Trades ─────────────────────────────────────────────────────────────────

class TestTrades:
    def test_insert_trade(self, temp_db):
        temp_db.upsert_ticker("NVDA")
        pos_id = temp_db.insert_position(
            "NVDA", "swing", date.today().isoformat(),
            500.0, 470.0, 560.0, 7.0, "Breakout setup"
        )
        trade_id = temp_db.insert_trade(
            pos_id, "NVDA", "buy", date.today().isoformat(),
            500.0, shares=5, pnl_pct=None,
        )
        assert trade_id > 0

    def test_partial_sell_trade(self, temp_db):
        temp_db.upsert_ticker("META")
        pos_id = temp_db.insert_position(
            "META", "position", date.today().isoformat(),
            450.0, 396.0, 540.0, 8.0, "Ad revenue recovery"
        )
        temp_db.insert_trade(pos_id, "META", "buy", date.today().isoformat(), 450.0)
        trade_id = temp_db.insert_trade(
            pos_id, "META", "partial_sell", date.today().isoformat(),
            540.0, pnl_pct=0.20, r_multiple=1.67,
        )
        assert trade_id > 0


# ── Scores ─────────────────────────────────────────────────────────────────

class TestScores:
    def test_insert_and_latest(self, temp_db):
        temp_db.upsert_ticker("AMZN")
        score_id = temp_db.insert_score(
            ticker="AMZN", stream="position",
            run_date=date.today().isoformat(),
            composite_score=7.9,
            passed_gate=True,
            sub_scores={"fundamentals": 8.5, "macro": 7.2, "ownership": 8.0, "sentiment": 7.5},
            claude_cost_usd=0.05,
        )
        assert score_id > 0
        latest = temp_db.get_latest_score("AMZN", "position")
        assert latest is not None
        assert abs(latest["composite_score"] - 7.9) < 0.01

    def test_confidence_flag_set_on_low_subscore(self, temp_db):
        temp_db.upsert_ticker("SOFI")
        temp_db.insert_score(
            ticker="SOFI", stream="swing",
            run_date=date.today().isoformat(),
            composite_score=6.0,
            passed_gate=False,
            sub_scores={"technical": 8.0, "volume_options": 7.0, "catalyst": 3.5, "sentiment": 5.0},
        )
        with temp_db.get_connection() as conn:
            row = conn.execute(
                "SELECT confidence_flag FROM scores WHERE ticker='SOFI'"
            ).fetchone()
        assert row["confidence_flag"] == 1


# ── Outcomes + performance ─────────────────────────────────────────────────

class TestOutcomes:
    def _seed_outcomes(self, db):
        db.upsert_ticker("PLTR")
        pos_id = db.insert_position(
            "PLTR", "swing", date.today().isoformat(),
            20.0, 18.8, 23.0, 7.2, "Breakout"
        )
        db.insert_outcome(
            pos_id, "PLTR", "swing", "win", 0.15,
            "target_1", r_multiple=2.5, hold_days=4,
        )

    def test_win_rate_empty(self, temp_db):
        result = temp_db.get_win_rate()
        assert result["total"] == 0
        assert result["win_rate"] is None

    def test_win_rate_with_data(self, temp_db):
        self._seed_outcomes(temp_db)
        result = temp_db.get_win_rate(stream="swing")
        assert result["total"] == 1
        assert result["win"] == 1
        assert result["win_rate"] == 1.0

    def test_expectancy_requires_ten_trades(self, temp_db):
        self._seed_outcomes(temp_db)
        # Only 1 trade — should return None
        assert temp_db.get_expectancy() is None


# ── Exit log ───────────────────────────────────────────────────────────────

class TestExitLog:
    def test_log_exit_trigger(self, temp_db):
        temp_db.upsert_ticker("AMD")
        pos_id = temp_db.insert_position(
            "AMD", "swing", date.today().isoformat(),
            150.0, 141.0, 170.0, 6.8, "Pullback to EMA"
        )
        temp_db.log_exit_trigger(
            pos_id, "AMD", "hard", "stop_loss",
            "full_exit", price_at_trigger=140.5,
            detail="Price crossed stop loss of $141.00",
        )
        with temp_db.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM exit_log WHERE position_id = ?", (pos_id,)
            ).fetchall()
        assert len(rows) == 1
        assert rows[0]["trigger_name"] == "stop_loss"


# ── System log ─────────────────────────────────────────────────────────────

class TestSystemLog:
    def test_log_run(self, temp_db):
        temp_db.log_run(
            run_type="daily", status="success",
            tickers_run=15, tickers_passed=3,
            claude_calls=60, claude_cost_usd=0.18,
            duration_secs=42.3,
        )
        with temp_db.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM system_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
        assert row["status"] == "success"
        assert row["tickers_run"] == 15
