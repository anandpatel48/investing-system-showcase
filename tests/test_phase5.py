"""
tests/test_phase5.py
─────────────────────
Phase 5 test suite — exit tracking + performance.

Tests:
  - earnings_collector: mock fallback determinism
  - exit_rules:          stop/target/time/trailing/earnings-buffer pure functions
  - exit_checker:        full/partial exit execution, DB writes, soft checks,
                          batch orchestration
  - performance:         win-rate/expectancy summary, signal attribution,
                          weight recalibration due check
"""

import importlib
import sys
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import (
    POSITION_TIME_STOP_DAYS,
    SWING_TIME_STOP_DAYS,
    SWING_TRAILING_STOP_PCT,
    POSITION_RESCORE_INTERVAL,
    POSITION_PARTIAL_SELL_FRAC,
    WEIGHT_RECAL_INTERVAL_DAYS,
)
from src.exits import exit_rules, exit_checker, performance


# ── Point DB at a temp file for tests ─────────────────────────────────────
@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Redirect every test to a fresh temp database."""
    db = tmp_path / "test.db"
    monkeypatch.setattr("config.settings.DB_PATH", db)
    import src.utils.database as dbmod
    importlib.reload(dbmod)
    dbmod.init_db()
    yield dbmod


# ── Helpers ────────────────────────────────────────────────────────────────

def _pos(**kwargs) -> dict:
    """Plain-dict position row for pure exit_rules tests (no DB needed)."""
    base = {
        "id": 1, "ticker": "AAPL", "stream": "position", "status": "open",
        "entry_date": date.today().isoformat(), "entry_price": 100.0,
        "stop_loss": 88.0, "target_1": 120.0, "target_2": 140.0,
        "trailing_stop": None, "high_water_mark": None, "shares": None,
    }
    base.update(kwargs)
    return base


def _get_position(dbmod, position_id: int, stream: str):
    return next(p for p in dbmod.get_open_positions(stream) if p["id"] == position_id)


def _make_position(dbmod, stream: str = "position", **overrides) -> dict:
    defaults = dict(
        ticker="AAPL",
        stream=stream,
        entry_date=date.today().isoformat(),
        entry_price=100.0,
        stop_loss=88.0 if stream == "position" else 94.0,
        target_1=120.0 if stream == "position" else 112.0,
        target_2=140.0 if stream == "position" else None,
        entry_score=7.5,
        thesis="Test thesis",
        shares=None,
        entry_score_detail={"fundamentals": 8.0, "macro": 7.0, "ownership": 7.5, "sentiment": 7.0},
    )
    defaults.update(overrides)
    dbmod.upsert_ticker(defaults["ticker"])
    pos_id = dbmod.insert_position(**defaults)
    return _get_position(dbmod, pos_id, stream)


def _business_days_later(start: date, n: int) -> date:
    d = start
    count = 0
    while count < n:
        d += timedelta(days=1)
        if np.is_busday(d):
            count += 1
    return d


# ── earnings_collector ───────────────────────────────────────────────────────

class TestEarningsCollector:
    def test_mock_earnings_date_is_deterministic(self):
        from src.data.earnings_collector import _mock_earnings_date
        d1 = _mock_earnings_date("AAPL", date(2026, 7, 16))
        d2 = _mock_earnings_date("AAPL", date(2026, 7, 16))
        assert d1 == d2

    def test_mock_earnings_date_on_or_after_as_of(self):
        from src.data.earnings_collector import _mock_earnings_date
        as_of = date(2026, 7, 16)
        d = date.fromisoformat(_mock_earnings_date("AAPL", as_of))
        assert d >= as_of

    def test_get_next_earnings_date_falls_back_to_mock(self):
        with patch("yfinance.Ticker", side_effect=Exception("no connection")):
            from src.data import earnings_collector
            importlib.reload(earnings_collector)
            result = earnings_collector.get_next_earnings_date("AAPL")
        assert result is not None
        date.fromisoformat(result)  # doesn't raise

    def test_get_days_to_earnings_returns_int_on_fallback(self):
        with patch("yfinance.Ticker", side_effect=Exception("no connection")):
            from src.data import earnings_collector
            importlib.reload(earnings_collector)
            days = earnings_collector.get_days_to_earnings("AAPL", as_of=date(2026, 7, 16))
        assert isinstance(days, int)
        assert days >= 0


# ── exit_rules — stop loss ──────────────────────────────────────────────────

class TestStopLoss:
    def test_triggers_at_stop(self):
        assert exit_rules.check_stop_loss(_pos(stop_loss=90.0), 90.0) is True

    def test_triggers_below_stop(self):
        assert exit_rules.check_stop_loss(_pos(stop_loss=90.0), 85.0) is True

    def test_not_triggered_above_stop(self):
        assert exit_rules.check_stop_loss(_pos(stop_loss=90.0), 95.0) is False


# ── exit_rules — time stop ──────────────────────────────────────────────────

class TestTimeStop:
    def test_position_time_stop_triggers(self):
        entry = date.today() - timedelta(days=POSITION_TIME_STOP_DAYS)
        pos = _pos(stream="position", entry_date=entry.isoformat())
        assert exit_rules.check_time_stop(pos, date.today()) is True

    def test_position_time_stop_not_yet(self):
        entry = date.today() - timedelta(days=POSITION_TIME_STOP_DAYS - 5)
        pos = _pos(stream="position", entry_date=entry.isoformat())
        assert exit_rules.check_time_stop(pos, date.today()) is False

    def test_swing_time_stop_triggers_on_trading_days(self):
        entry = date.today()
        as_of = _business_days_later(entry, SWING_TIME_STOP_DAYS)
        pos = _pos(stream="swing", entry_date=entry.isoformat())
        assert exit_rules.check_time_stop(pos, as_of) is True

    def test_swing_time_stop_not_yet(self):
        entry = date.today()
        as_of = _business_days_later(entry, SWING_TIME_STOP_DAYS - 1)
        pos = _pos(stream="swing", entry_date=entry.isoformat())
        assert exit_rules.check_time_stop(pos, as_of) is False


# ── exit_rules — targets ────────────────────────────────────────────────────

class TestTargets:
    def test_target_1_only(self):
        pos = _pos(target_1=120.0, target_2=140.0)
        assert exit_rules.check_targets(pos, 125.0) == ["target_1"]

    def test_both_targets_hit(self):
        pos = _pos(target_1=120.0, target_2=140.0)
        assert exit_rules.check_targets(pos, 150.0) == ["target_1", "target_2"]

    def test_no_targets_hit(self):
        pos = _pos(target_1=120.0, target_2=140.0)
        assert exit_rules.check_targets(pos, 110.0) == []

    def test_swing_stream_never_returns_targets(self):
        pos = _pos(stream="swing", target_1=120.0)
        assert exit_rules.check_targets(pos, 999.0) == []


# ── exit_rules — trailing stop ──────────────────────────────────────────────

class TestTrailingStop:
    def test_not_activated_below_trigger(self):
        pos = _pos(stream="swing", entry_price=100.0, high_water_mark=None)
        triggered, hwm, level = exit_rules.check_trailing_stop(pos, 105.0)  # +5% < 8% trigger
        assert triggered is False
        assert level is None
        assert hwm == 105.0

    def test_activates_and_sets_level(self):
        pos = _pos(stream="swing", entry_price=100.0, high_water_mark=100.0)
        triggered, hwm, level = exit_rules.check_trailing_stop(pos, 110.0)  # +10% >= 8% trigger
        assert triggered is False
        assert hwm == 110.0
        assert level == round(110.0 * (1 - SWING_TRAILING_STOP_PCT), 4)

    def test_triggers_when_price_drops_below_trail_level(self):
        pos = _pos(stream="swing", entry_price=100.0, high_water_mark=110.0)
        trail_level = round(110.0 * (1 - SWING_TRAILING_STOP_PCT), 4)
        triggered, hwm, level = exit_rules.check_trailing_stop(pos, trail_level - 0.5)
        assert triggered is True
        assert hwm == 110.0  # price below hwm — doesn't raise it
        assert level == trail_level


# ── exit_rules — earnings buffer ────────────────────────────────────────────

class TestEarningsBuffer:
    def test_triggers_within_buffer(self):
        assert exit_rules.check_earnings_buffer(_pos(stream="swing"), 1) is True

    def test_safe_outside_buffer(self):
        assert exit_rules.check_earnings_buffer(_pos(stream="swing"), 10) is False

    def test_safe_when_unknown(self):
        assert exit_rules.check_earnings_buffer(_pos(stream="swing"), None) is False

    def test_position_stream_never_triggers(self):
        assert exit_rules.check_earnings_buffer(_pos(stream="position"), 0) is False


# ── exit_checker — hard exits ───────────────────────────────────────────────

class TestFullExit:
    def test_stop_loss_full_exit_writes_all_rows(self, temp_db):
        pos = _make_position(temp_db, stream="position", entry_price=100.0,
                              stop_loss=88.0, shares=10)
        result = exit_checker.check_position(pos, {"price": 85.0})

        assert result["action"] == "exit"
        assert result["detail"] == "stop_loss"
        assert temp_db.get_open_positions("position") == []

        with temp_db.get_connection() as conn:
            prow = conn.execute("SELECT * FROM positions WHERE id=?", (pos["id"],)).fetchone()
            assert prow["status"] == "closed"
            assert prow["exit_reason"] == "stop"
            assert prow["exit_price"] == 85.0

            trow = conn.execute("SELECT * FROM trades WHERE position_id=?", (pos["id"],)).fetchone()
            assert trow["action"] == "sell"
            assert trow["shares"] == 10

            orow = conn.execute("SELECT * FROM outcomes WHERE position_id=?", (pos["id"],)).fetchone()
            assert orow["outcome"] == "loss"
            assert orow["exit_reason"] == "stop"
            assert orow["entry_fundamentals"] == 8.0

            erow = conn.execute("SELECT * FROM exit_log WHERE position_id=?", (pos["id"],)).fetchone()
            assert erow["trigger_name"] == "stop_loss"

    def test_no_exit_between_stop_and_target(self, temp_db):
        pos = _make_position(temp_db, stream="position", entry_price=100.0,
                              stop_loss=88.0, target_1=120.0)
        result = exit_checker.check_position(pos, {"price": 105.0})
        assert result["action"] == "hold"
        assert temp_db.get_open_positions("position")[0]["status"] == "open"

    def test_skips_when_no_price_data(self, temp_db):
        pos = _make_position(temp_db, stream="position")
        result = exit_checker.check_position(pos, {})
        assert result["action"] == "skipped"


class TestPartialExit:
    def test_target_hit_with_shares_computes_trim(self, temp_db):
        pos = _make_position(temp_db, stream="position", entry_price=100.0, stop_loss=88.0,
                              target_1=120.0, target_2=140.0, shares=30)
        result = exit_checker.check_position(pos, {"price": 125.0})

        assert result["action"] == "partial_exit"
        assert result["detail"] == "target_1"
        with temp_db.get_connection() as conn:
            prow = conn.execute("SELECT * FROM positions WHERE id=?", (pos["id"],)).fetchone()
            assert prow["status"] == "partial"

            trow = conn.execute("SELECT * FROM trades WHERE position_id=?", (pos["id"],)).fetchone()
            assert trow["action"] == "partial_sell"
            assert trow["shares"] == pytest.approx(30 * POSITION_PARTIAL_SELL_FRAC)
            assert trow["pnl_dollars"] is not None

    def test_target_hit_without_shares_logs_pct_only(self, temp_db):
        pos = _make_position(temp_db, stream="position", entry_price=100.0, stop_loss=88.0,
                              target_1=120.0, target_2=140.0, shares=None)
        result = exit_checker.check_position(pos, {"price": 125.0})

        assert result["action"] == "partial_exit"
        with temp_db.get_connection() as conn:
            trow = conn.execute("SELECT * FROM trades WHERE position_id=?", (pos["id"],)).fetchone()
            assert trow["shares"] is None
            assert trow["pnl_dollars"] is None
            assert trow["pnl_pct"] is not None

    def test_both_targets_hit_in_one_check_creates_two_trades(self, temp_db):
        pos = _make_position(temp_db, stream="position", entry_price=100.0, stop_loss=88.0,
                              target_1=120.0, target_2=140.0, shares=30)
        result = exit_checker.check_position(pos, {"price": 150.0})

        assert result["action"] == "partial_exit"
        assert result["detail"] == "target_2"
        with temp_db.get_connection() as conn:
            trades = conn.execute(
                "SELECT * FROM trades WHERE position_id=? ORDER BY id", (pos["id"],)
            ).fetchall()
        assert len(trades) == 2
        assert trades[0]["notes"] == "target=target_1"
        assert trades[1]["notes"] == "target=target_2"


class TestTrailingStopIntegration:
    def test_activation_persists_high_water_mark(self, temp_db):
        pos = _make_position(temp_db, stream="swing", entry_price=100.0, stop_loss=94.0)
        result = exit_checker.check_position(pos, {"price": 110.0})  # +10% activates trailing

        assert result["action"] == "hold"
        with temp_db.get_connection() as conn:
            prow = conn.execute("SELECT * FROM positions WHERE id=?", (pos["id"],)).fetchone()
            assert prow["high_water_mark"] == 110.0
            assert prow["trailing_stop"] == pytest.approx(110.0 * (1 - SWING_TRAILING_STOP_PCT))

    def test_triggers_full_exit_when_price_falls_below_trail(self, temp_db):
        pos = _make_position(temp_db, stream="swing", entry_price=100.0, stop_loss=94.0)
        trail_level = round(110.0 * (1 - SWING_TRAILING_STOP_PCT), 4)
        temp_db.update_position(pos["id"], high_water_mark=110.0, trailing_stop=trail_level)
        pos = _get_position(temp_db, pos["id"], "swing")

        result = exit_checker.check_position(pos, {"price": trail_level - 1.0})
        assert result["action"] == "exit"
        assert result["detail"] == "trailing_stop"
        assert temp_db.get_open_positions("swing") == []


class TestEarningsBufferIntegration:
    def test_earnings_within_buffer_forces_swing_exit(self, temp_db):
        pos = _make_position(temp_db, stream="swing", entry_price=100.0, stop_loss=94.0)
        result = exit_checker.check_position(pos, {"price": 101.0}, days_to_earnings=1)
        assert result["action"] == "exit"
        assert result["detail"] == "earnings_buffer"


# ── exit_checker — soft checks ──────────────────────────────────────────────

class TestSoftChecks:
    _BUNDLE = {"technicals": {}, "fundamental_summary": {}, "news": [], "signals": {}}

    def test_thesis_exit_triggers_full_exit(self, temp_db):
        entry = date.today() - timedelta(days=POSITION_RESCORE_INTERVAL)
        pos = _make_position(temp_db, stream="position", entry_date=entry.isoformat())
        thesis_return = {
            "thesis_intact": False, "recommendation": "exit", "rationale": "thesis broken",
            "decay_signals": [], "supporting_signals": [], "confidence": 8.0,
        }
        with patch("src.exits.exit_checker.check_thesis_decay", return_value=thesis_return):
            result = exit_checker.check_position(pos, {"price": 100.0}, bundle=self._BUNDLE)

        assert result["action"] == "exit"
        assert result["detail"] == "thesis_decay"
        with temp_db.get_connection() as conn:
            orow = conn.execute("SELECT * FROM outcomes WHERE position_id=?", (pos["id"],)).fetchone()
            assert orow["exit_reason"] == "thesis"
            assert orow["thesis_was_correct"] == 0

    def test_thesis_monitor_does_not_close_position(self, temp_db):
        entry = date.today() - timedelta(days=POSITION_RESCORE_INTERVAL)
        pos = _make_position(temp_db, stream="position", entry_date=entry.isoformat())
        thesis_return = {
            "thesis_intact": True, "recommendation": "monitor", "rationale": "watch closely",
            "decay_signals": [], "supporting_signals": [], "confidence": 6.0,
        }
        with patch("src.exits.exit_checker.check_thesis_decay", return_value=thesis_return), \
             patch("src.exits.exit_checker.score_ticker", return_value={"composite_score": 7.0}):
            result = exit_checker.check_position(pos, {"price": 100.0}, bundle=self._BUNDLE)

        assert result["action"] == "hold"
        assert temp_db.get_open_positions("position")[0]["status"] == "open"

    def test_score_drop_triggers_exit(self, temp_db):
        entry = date.today() - timedelta(days=POSITION_RESCORE_INTERVAL)
        pos = _make_position(temp_db, stream="position", entry_date=entry.isoformat())
        thesis_return = {
            "thesis_intact": True, "recommendation": "hold", "rationale": "ok",
            "decay_signals": [], "supporting_signals": [], "confidence": 6.0,
        }
        with patch("src.exits.exit_checker.check_thesis_decay", return_value=thesis_return), \
             patch("src.exits.exit_checker.score_ticker", return_value={"composite_score": 3.0}):
            result = exit_checker.check_position(pos, {"price": 100.0}, bundle=self._BUNDLE)

        assert result["action"] == "exit"
        assert result["detail"] == "score_drop"

    def test_soft_checks_skipped_when_not_due(self, temp_db):
        entry = date.today() - timedelta(days=1)  # not a multiple of POSITION_RESCORE_INTERVAL
        pos = _make_position(temp_db, stream="position", entry_date=entry.isoformat())
        with patch("src.exits.exit_checker.check_thesis_decay") as mock_thesis:
            result = exit_checker.check_position(pos, {"price": 100.0}, bundle=self._BUNDLE)
        mock_thesis.assert_not_called()
        assert result["action"] == "hold"


# ── exit_checker — batch orchestration ──────────────────────────────────────

class TestCheckAllOpenPositions:
    def test_runs_across_multiple_positions(self, temp_db):
        _make_position(temp_db, stream="position", ticker="AAPL", entry_price=100.0, stop_loss=88.0)
        _make_position(temp_db, stream="swing", ticker="NVDA", entry_price=200.0, stop_loss=188.0)

        def fake_quote(ticker):
            return {"price": 80.0} if ticker == "AAPL" else {"price": 205.0}

        with patch("src.exits.exit_checker.get_current_quote", side_effect=fake_quote), \
             patch("src.exits.exit_checker.get_days_to_earnings", return_value=None):
            results = exit_checker.check_all_open_positions()

        by_ticker = {r["ticker"]: r for r in results}
        assert by_ticker["AAPL"]["action"] == "exit"
        assert by_ticker["NVDA"]["action"] == "hold"

        with temp_db.get_connection() as conn:
            log = conn.execute(
                "SELECT * FROM system_log WHERE run_type='exit_check'"
            ).fetchone()
            assert log["tickers_run"] == 2
            assert log["tickers_passed"] == 1
            assert log["status"] == "success"

    def test_quote_failure_marks_skipped_and_partial_run_status(self, temp_db):
        _make_position(temp_db, stream="position", ticker="AAPL")

        with patch("src.exits.exit_checker.get_current_quote", side_effect=Exception("api down")):
            results = exit_checker.check_all_open_positions()

        assert results[0]["action"] == "skipped"
        with temp_db.get_connection() as conn:
            log = conn.execute(
                "SELECT * FROM system_log WHERE run_type='exit_check'"
            ).fetchone()
            assert log["status"] == "partial"

    def test_builds_bundle_and_runs_soft_checks_when_rescore_due(self, temp_db):
        entry = date.today() - timedelta(days=POSITION_RESCORE_INTERVAL)
        _make_position(temp_db, stream="position", ticker="AAPL", entry_date=entry.isoformat())
        fake_bundle = {"technicals": {}, "fundamental_summary": {}, "news": [], "signals": {}}
        thesis_return = {
            "thesis_intact": True, "recommendation": "hold", "rationale": "fine",
            "decay_signals": [], "supporting_signals": [], "confidence": 7.0,
        }
        with patch("src.exits.exit_checker.get_current_quote", return_value={"price": 100.0}), \
             patch("src.exits.exit_checker.get_days_to_earnings", return_value=None), \
             patch("src.exits.exit_checker.ingest_ticker", return_value=fake_bundle) as mock_ingest, \
             patch("src.exits.exit_checker.check_thesis_decay", return_value=thesis_return), \
             patch("src.exits.exit_checker.score_ticker", return_value={"composite_score": 7.0}):
            exit_checker.check_all_open_positions()

        mock_ingest.assert_called_once()


# ── database — shares-sold helper ───────────────────────────────────────────

class TestSharesSold:
    def test_zero_when_no_trades(self, temp_db):
        pos = _make_position(temp_db, shares=10)
        assert temp_db.get_shares_sold(pos["id"]) == 0.0

    def test_sums_partial_and_full_sales(self, temp_db):
        pos = _make_position(temp_db, shares=10)
        temp_db.insert_trade(pos["id"], "AAPL", "partial_sell", date.today().isoformat(), 110.0, shares=3)
        temp_db.insert_trade(pos["id"], "AAPL", "sell", date.today().isoformat(), 120.0, shares=7)
        assert temp_db.get_shares_sold(pos["id"]) == 10.0


# ── performance ──────────────────────────────────────────────────────────────

class TestPerformance:
    def test_summary_below_min_trades_has_no_expectancy(self, temp_db):
        pos = _make_position(temp_db)
        temp_db.insert_outcome(position_id=pos["id"], ticker="AAPL", stream="position",
                                outcome="win", pnl_pct=5.0, exit_reason="stop")
        summary = performance.get_performance_summary("position")
        assert summary["total"] == 1
        assert summary["expectancy"] is None

    def test_attribution_report_groups_by_outcome(self, temp_db):
        pos = _make_position(temp_db)
        temp_db.insert_outcome(
            position_id=pos["id"], ticker="AAPL", stream="position",
            outcome="win", pnl_pct=5.0, exit_reason="stop",
            entry_scores={"composite": 8.0, "fundamentals": 8.5},
        )
        report = performance.get_attribution_report("position")
        assert "win" in report
        assert report["win"]["entry_composite"] == pytest.approx(8.0)

    def test_weight_recalibration_due_when_never_calibrated(self, temp_db):
        assert performance.is_weight_recalibration_due("position") is True

    def test_weight_recalibration_not_due_recently(self, temp_db):
        with temp_db.get_connection() as conn:
            conn.execute(
                "INSERT INTO weight_history (stream, effective_date) VALUES (?, ?)",
                ("position", date.today().isoformat()),
            )
        assert performance.is_weight_recalibration_due("position") is False

    def test_weight_recalibration_due_after_interval(self, temp_db):
        old_date = (date.today() - timedelta(days=WEIGHT_RECAL_INTERVAL_DAYS + 5)).isoformat()
        with temp_db.get_connection() as conn:
            conn.execute(
                "INSERT INTO weight_history (stream, effective_date) VALUES (?, ?)",
                ("position", old_date),
            )
        assert performance.is_weight_recalibration_due("position") is True
