"""
tests/test_pipeline.py
────────────────────────
Tests for src/pipeline.py — the ingest -> score -> exit-check -> report
orchestration used by both run.py and dashboard.py.

All external stages (ingestion, scoring, exit-checking, report generation)
are monkeypatched so this never makes a real Claude/network call.
"""

import importlib
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import pipeline


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Redirect every test to a fresh temp database."""
    db = tmp_path / "test.db"
    monkeypatch.setattr("config.settings.DB_PATH", db)
    import src.utils.database as dbmod
    importlib.reload(dbmod)
    dbmod.init_db()
    yield dbmod


def _fake_bundle(ticker: str, errors=None) -> dict:
    return {"ticker": ticker, "run_date": date.today().isoformat(), "errors": errors or []}


def _fake_score_result(passed_position=False, passed_swing=False, n_agents=2, cost=0.01):
    def _stream(passed):
        return {
            "passed_gate": passed,
            "agent_outputs": {f"agent_{i}": {} for i in range(n_agents)},
            "total_cost_usd": cost,
        }
    return {"position": _stream(passed_position), "swing": _stream(passed_swing)}


class TestRunPipeline:
    def test_aggregates_across_tickers(self, monkeypatch):
        bundles = [_fake_bundle("AAPL"), _fake_bundle("MSFT"), _fake_bundle("TSLA")]
        monkeypatch.setattr(pipeline, "ingest_watchlist", lambda tickers, run_date=None: bundles)

        results = {
            "AAPL": _fake_score_result(passed_position=True, n_agents=3, cost=0.02),
            "MSFT": _fake_score_result(passed_position=False, passed_swing=True, n_agents=2, cost=0.01),
            "TSLA": _fake_score_result(n_agents=2, cost=0.01),
        }
        monkeypatch.setattr(pipeline, "score_ticker",
                             lambda ticker, stream, bundle, run_date=None: results[ticker])
        monkeypatch.setattr(pipeline, "check_all_open_positions",
                             lambda as_of_date=None: [{"action": "exit"}, {"action": "hold"}])
        monkeypatch.setattr(pipeline, "generate_report",
                             lambda as_of_date=None: Path("/tmp/fake_report.xlsx"))

        logged = {}
        monkeypatch.setattr(pipeline, "log_run", lambda **kwargs: logged.update(kwargs))

        summary = pipeline.run_pipeline(tickers=["AAPL", "MSFT", "TSLA"])

        assert summary["tickers_run"] == 3
        assert summary["tickers_passed"] == 2  # AAPL (position) + MSFT (swing)
        assert summary["claude_calls"] == (3 + 3) + (2 + 2) + (2 + 2)  # both streams, per ticker
        assert summary["claude_cost_usd"] == pytest.approx(0.02 * 2 + 0.01 * 2 + 0.01 * 2)
        assert summary["exits_triggered"] == 1
        assert summary["report_path"] == Path("/tmp/fake_report.xlsx")
        assert summary["errors"] == []

        assert logged["run_type"] == "daily"
        assert logged["tickers_run"] == 3
        assert logged["tickers_passed"] == 2
        assert logged["status"] == "success"

    def test_respects_max_tickers_per_run(self, monkeypatch):
        monkeypatch.setattr(pipeline, "MAX_TICKERS_PER_RUN", 2)
        seen_tickers = {}

        def _fake_ingest(tickers, run_date=None):
            seen_tickers["tickers"] = tickers
            return [_fake_bundle(t) for t in tickers]

        monkeypatch.setattr(pipeline, "ingest_watchlist", _fake_ingest)
        monkeypatch.setattr(pipeline, "score_ticker",
                             lambda ticker, stream, bundle, run_date=None: _fake_score_result())
        monkeypatch.setattr(pipeline, "check_all_open_positions", lambda as_of_date=None: [])
        monkeypatch.setattr(pipeline, "generate_report", lambda as_of_date=None: Path("/tmp/r.xlsx"))
        monkeypatch.setattr(pipeline, "log_run", lambda **kwargs: None)

        summary = pipeline.run_pipeline(tickers=["A", "B", "C", "D"])

        assert seen_tickers["tickers"] == ["A", "B"]
        assert summary["tickers_run"] == 2

    def test_ticker_scoring_exception_is_caught_and_logged(self, monkeypatch):
        bundles = [_fake_bundle("AAPL"), _fake_bundle("BADCO")]
        monkeypatch.setattr(pipeline, "ingest_watchlist", lambda tickers, run_date=None: bundles)

        def _fake_score(ticker, stream, bundle, run_date=None):
            if ticker == "BADCO":
                raise RuntimeError("agent exploded")
            return _fake_score_result(passed_position=True)

        monkeypatch.setattr(pipeline, "score_ticker", _fake_score)
        monkeypatch.setattr(pipeline, "check_all_open_positions", lambda as_of_date=None: [])
        monkeypatch.setattr(pipeline, "generate_report", lambda as_of_date=None: Path("/tmp/r.xlsx"))
        monkeypatch.setattr(pipeline, "log_run", lambda **kwargs: None)

        summary = pipeline.run_pipeline(tickers=["AAPL", "BADCO"])

        assert summary["tickers_run"] == 2
        assert summary["tickers_passed"] == 1
        assert any("BADCO" in e for e in summary["errors"])

    def test_ingestion_errors_are_recorded_but_do_not_abort(self, monkeypatch):
        bundles = [_fake_bundle("AAPL", errors=["price fetch failed"])]
        monkeypatch.setattr(pipeline, "ingest_watchlist", lambda tickers, run_date=None: bundles)
        monkeypatch.setattr(pipeline, "score_ticker",
                             lambda ticker, stream, bundle, run_date=None: _fake_score_result())
        monkeypatch.setattr(pipeline, "check_all_open_positions", lambda as_of_date=None: [])
        monkeypatch.setattr(pipeline, "generate_report", lambda as_of_date=None: Path("/tmp/r.xlsx"))
        monkeypatch.setattr(pipeline, "log_run", lambda **kwargs: None)

        summary = pipeline.run_pipeline(tickers=["AAPL"])

        assert summary["tickers_run"] == 1
        assert any("price fetch failed" in e for e in summary["errors"])

    def test_default_tickers_come_from_watchlist(self, monkeypatch):
        from config.settings import WATCHLIST, MAX_TICKERS_PER_RUN
        seen = {}
        monkeypatch.setattr(pipeline, "ingest_watchlist",
                             lambda tickers, run_date=None: seen.setdefault("tickers", tickers) and [])
        monkeypatch.setattr(pipeline, "score_ticker",
                             lambda ticker, stream, bundle, run_date=None: _fake_score_result())
        monkeypatch.setattr(pipeline, "check_all_open_positions", lambda as_of_date=None: [])
        monkeypatch.setattr(pipeline, "generate_report", lambda as_of_date=None: Path("/tmp/r.xlsx"))
        monkeypatch.setattr(pipeline, "log_run", lambda **kwargs: None)

        pipeline.run_pipeline()

        assert seen["tickers"] == WATCHLIST[:MAX_TICKERS_PER_RUN]
