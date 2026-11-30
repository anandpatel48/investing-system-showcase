"""
tests/test_phase6.py
─────────────────────
Phase 6 test suite — local Excel reporting.

Tests:
  - database: get_recent_passed_scores, get_recent_exit_log
  - excel_report: each sheet-builder handles both seeded and empty-DB cases
  - generate_report: writes a workbook with all expected sheets
"""

import importlib
import sys
from datetime import date, timedelta
from pathlib import Path

import openpyxl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reporting import excel_report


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


@pytest.fixture(autouse=True)
def mock_quote(monkeypatch):
    """Never hit the network for a live quote during tests."""
    def _fake_quote(ticker):
        return {"ticker": ticker.upper(), "price": 110.0}
    monkeypatch.setattr(excel_report, "get_current_quote", _fake_quote)


# ── Helpers ────────────────────────────────────────────────────────────────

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
        shares=10,
        entry_score_detail={"fundamentals": 8.0, "macro": 7.0, "ownership": 7.5, "sentiment": 7.0},
    )
    defaults.update(overrides)
    dbmod.upsert_ticker(defaults["ticker"])
    pos_id = dbmod.insert_position(**defaults)
    return next(p for p in dbmod.get_open_positions(stream) if p["id"] == pos_id)


def _make_passed_score(dbmod, ticker="NVDA", stream="position", composite_score=8.1):
    dbmod.upsert_ticker(ticker)
    dbmod.insert_score(
        ticker=ticker, stream=stream, run_date=date.today().isoformat(),
        composite_score=composite_score, passed_gate=True,
        sub_scores={"fundamentals": 8.5, "macro": 7.8, "ownership": 8.0, "sentiment": 7.9},
    )


# ── database helpers ────────────────────────────────────────────────────────

class TestDatabaseHelpers:
    def test_get_recent_passed_scores_filters_gate_and_orders_desc(self, temp_db):
        _make_passed_score(temp_db, "NVDA", "position", composite_score=7.5)
        _make_passed_score(temp_db, "AMD", "position", composite_score=9.0)
        temp_db.upsert_ticker("TSLA")
        temp_db.insert_score(
            ticker="TSLA", stream="position", run_date=date.today().isoformat(),
            composite_score=3.0, passed_gate=False,
            sub_scores={"fundamentals": 2.0, "macro": 3.0, "ownership": 3.0, "sentiment": 3.0},
        )
        rows = temp_db.get_recent_passed_scores()
        assert [r["ticker"] for r in rows] == ["AMD", "NVDA"]

    def test_get_recent_passed_scores_stream_filter(self, temp_db):
        _make_passed_score(temp_db, "NVDA", "position")
        _make_passed_score(temp_db, "SOFI", "swing")
        rows = temp_db.get_recent_passed_scores(stream="swing")
        assert [r["ticker"] for r in rows] == ["SOFI"]

    def test_get_recent_passed_scores_empty(self, temp_db):
        assert temp_db.get_recent_passed_scores() == []

    def test_get_recent_exit_log_orders_desc_and_filters_window(self, temp_db):
        pos = _make_position(temp_db)
        temp_db.log_exit_trigger(pos["id"], pos["ticker"], "hard", "stop_loss", "full_exit", 88.0)
        rows = temp_db.get_recent_exit_log(lookback_days=7)
        assert len(rows) == 1
        assert rows[0]["trigger_name"] == "stop_loss"

    def test_get_recent_exit_log_empty(self, temp_db):
        assert temp_db.get_recent_exit_log() == []


# ── sheet builders ──────────────────────────────────────────────────────────

class TestSheetBuilders:
    def test_new_plays_df_with_data(self, temp_db):
        _make_passed_score(temp_db, "NVDA", "position", composite_score=8.1)
        rows = temp_db.get_recent_passed_scores()
        df = excel_report._new_plays_df(rows)
        assert list(df["ticker"]) == ["NVDA"]
        assert df["composite_score"].iloc[0] == 8.1

    def test_new_plays_df_empty_is_placeholder(self):
        df = excel_report._new_plays_df([])
        assert len(df) == 1
        assert "gate" in df["ticker"].iloc[0]

    def test_open_positions_df_computes_unrealized_pnl(self, temp_db):
        _make_position(temp_db, entry_price=100.0, stop_loss=88.0, target_1=120.0)
        rows = temp_db.get_open_positions()
        df = excel_report._open_positions_df(rows)
        assert df["current_price"].iloc[0] == 110.0
        assert df["unrealized_pnl_pct"].iloc[0] == pytest.approx(0.10)

    def test_open_positions_df_empty(self):
        df = excel_report._open_positions_df([])
        assert len(df) == 1
        assert df["ticker"].iloc[0] == "No open positions"

    def test_open_positions_df_quote_failure_leaves_blank(self, temp_db, monkeypatch):
        def _boom(ticker):
            raise RuntimeError("network down")
        monkeypatch.setattr(excel_report, "get_current_quote", _boom)
        _make_position(temp_db)
        rows = temp_db.get_open_positions()
        df = excel_report._open_positions_df(rows)
        assert df["current_price"].iloc[0] is None
        assert df["unrealized_pnl_pct"].iloc[0] is None

    def test_exit_log_df_with_data(self, temp_db):
        pos = _make_position(temp_db)
        temp_db.log_exit_trigger(pos["id"], pos["ticker"], "hard", "stop_loss", "full_exit", 88.0)
        rows = temp_db.get_recent_exit_log()
        df = excel_report._exit_log_df(rows, 7)
        assert df["trigger_name"].iloc[0] == "stop_loss"

    def test_exit_log_df_empty(self):
        df = excel_report._exit_log_df([], 7)
        assert len(df) == 1
        assert "No exits" in df["ticker"].iloc[0]

    def test_performance_df_normalizes_pnl_to_fraction(self, temp_db):
        # Seed >= EXPECTANCY_MIN_TRADES wins so expectancy is non-None.
        for i in range(10):
            pos = _make_position(temp_db, ticker=f"T{i}")
            temp_db.insert_outcome(
                position_id=pos["id"], ticker=pos["ticker"], stream="position",
                outcome="win", pnl_pct=10.0, exit_reason="target",
            )
        df = excel_report._performance_df()
        combined = df[df["stream"] == "combined"].iloc[0]
        assert combined["avg_win_pnl"] == pytest.approx(0.10)
        assert combined["expectancy"] is not None

    def test_attribution_df_empty(self, temp_db):
        df = excel_report._attribution_df()
        assert len(df) == 1

    def test_weights_df_flags_recalibration_due_when_never_calibrated(self, temp_db):
        df = excel_report._weights_df()
        assert set(df["stream"]) == {"position", "swing"}
        assert df["is_recal_due"].all()


# ── full workbook ────────────────────────────────────────────────────────────

class TestGenerateReport:
    def test_generate_report_empty_db_writes_all_sheets(self, temp_db, tmp_path):
        path = excel_report.generate_report(as_of_date=date(2026, 7, 21), output_dir=tmp_path)
        assert path.exists()
        wb = openpyxl.load_workbook(path)
        assert wb.sheetnames == [
            "Summary", "New Plays", "Open Positions", "Exit Log",
            "Performance", "Attribution", "Weights",
        ]

    def test_generate_report_with_seeded_data_matches_row_counts(self, temp_db, tmp_path):
        _make_passed_score(temp_db, "NVDA", "position")
        pos = _make_position(temp_db, ticker="AAPL")
        temp_db.log_exit_trigger(pos["id"], pos["ticker"], "hard", "stop_loss", "full_exit", 88.0)

        path = excel_report.generate_report(as_of_date=date(2026, 7, 21), output_dir=tmp_path)
        wb = openpyxl.load_workbook(path)

        new_plays_sheet = wb["New Plays"]
        assert new_plays_sheet.max_row == 2  # header + 1 row

        open_positions_sheet = wb["Open Positions"]
        assert open_positions_sheet.max_row == 2

        exit_log_sheet = wb["Exit Log"]
        assert exit_log_sheet.max_row == 2

        summary_sheet = wb["Summary"]
        summary_values = {row[0].value: row[1].value for row in summary_sheet.iter_rows(min_row=2)}
        assert summary_values["New plays (gated)"] == 1
        assert summary_values["Open positions"] == 1
        assert summary_values["Exits triggered"] == 1
