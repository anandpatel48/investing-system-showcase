"""
tests/test_phase10.py
──────────────────────
Phase 10 — MCP server.

Unit tests call the tool functions directly against a temp DB (no network, no
API). One end-to-end test launches the server over stdio with the official MCP
client — this catches anything that writes to stdout and corrupts the protocol.
"""

import asyncio
import json
import sys
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr("config.settings.DB_PATH", tmp_path / "test.db")
    import importlib
    import src.utils.database as dbmod
    importlib.reload(dbmod)
    dbmod.init_db()
    import mcp_server
    monkeypatch.setattr(mcp_server, "db", dbmod)
    mcp_server._session_spend["usd"] = 0.0
    yield dbmod


@pytest.fixture
def server():
    import mcp_server
    return mcp_server


def _seed_play(db, ticker="NVDA", stream="swing", score=7.2):
    db.upsert_ticker(ticker)
    db.insert_score(ticker=ticker, stream=stream, run_date=date.today().isoformat(),
                    composite_score=score, passed_gate=True,
                    sub_scores={"technical": 7.5, "sentiment": 6.0},
                    raw_outputs={"technical": json.dumps({"rationale": "Price above both EMAs."})})


class TestReadTools:
    def test_new_plays_include_rationale(self, server, temp_db):
        _seed_play(temp_db)
        out = server.get_new_plays()
        assert out["count"] == 1
        p = out["plays"][0]
        assert p["ticker"] == "NVDA" and p["sub_scores"]["technical_score"] == 7.5
        assert p["rationales"]["technical"] == "Price above both EMAs."

    def test_new_plays_stream_filter(self, server, temp_db):
        _seed_play(temp_db, stream="swing")
        assert server.get_new_plays(stream="position")["count"] == 0

    def test_open_positions(self, server, temp_db):
        temp_db.upsert_ticker("AAPL")
        temp_db.insert_position(ticker="AAPL", stream="swing", entry_date="2026-11-10", entry_price=100.0,
                                stop_loss=94.0, target_1=112.0, entry_score=7.0, thesis="t")
        out = server.get_open_positions()
        assert out["count"] == 1 and out["positions"][0]["stop_loss"] == 94.0

    def test_llm_spend_aggregates(self, server, temp_db):
        temp_db.insert_llm_call(model="m", status="ok", agent="technical", context="eval",
                                cost_usd=0.01, latency_ms=1000, cache_read_tokens=500)
        temp_db.insert_llm_call(model="m", status="parse_error", agent="technical", context="eval",
                                cost_usd=0.02, latency_ms=3000)
        out = server.get_llm_spend()
        assert out["total"]["calls"] == 2 and out["total"]["spend_usd"] == 0.03
        assert out["total"]["failures"] == 1 and out["total"]["p50_latency_ms"] == 2000
        assert out["failure_statuses"] == ["parse_error"]

    def test_llm_spend_empty(self, server):
        assert server.get_llm_spend()["calls"] == 0

    def test_research_runs_and_trace(self, server, temp_db):
        temp_db.insert_agent_trace("r1", "NVDA", 1, "tool_call", "get_technicals", {"evidence_id": "E1"})
        temp_db.insert_agent_trace("r1", "NVDA", 2, "memo", "submit_memo", {"stance": "neutral"})
        runs = server.list_research_runs()["runs"]
        assert runs[0]["run_id"] == "r1" and runs[0]["has_memo"] and runs[0]["steps"] == 2
        trace = server.get_research_trace("r1")
        assert [s["event"] for s in trace["steps"]] == ["tool_call", "memo"]

    def test_unknown_trace(self, server):
        assert "error" in server.get_research_trace("nope")

    def test_backtest_summary_uses_committed_results(self, server):
        out = server.get_backtest_summary()
        if not out.get("available"):
            pytest.skip("no backtest artifacts in this checkout")
        assert "llm_score" in out["out_of_sample"]["signals"] and out["limitations"]
        assert "matched_selectivity" in out

    def test_eval_results(self, server):
        out = server.get_eval_results()
        if not out.get("available"):
            pytest.skip("no eval artifacts in this checkout")
        assert out["models"] and "items" not in out["models"][0]


class TestPaidTools:
    fake = {"run_id": "x", "ticker": "NVDA", "model": "claude-haiku-5-5", "status": "ok", "error": None,
            "memo": {"stance": "neutral"}, "citations": {"valid": True}, "tool_calls": 2, "turns": 2,
            "cost_usd": 0.4, "evidence": {"E1": {"tool": "get_technicals", "available": True}}}

    def test_research_tracks_spend_and_caps(self, server, monkeypatch):
        monkeypatch.setattr("config.settings.MCP_MAX_SPEND_USD", 1.0)
        with patch("src.agents.research_agent.run_research", return_value=dict(self.fake)) as m:
            a, b, c = (server.run_research("nvda") for _ in range(3))
        assert m.call_count == 3 and b["session_spend_usd"] == 0.8
        d = server.run_research("nvda")   # 1.2 spent > 1.0 cap
        assert "cap" in d["error"]
        assert a["evidence_index"] == {"E1": {"tool": "get_technicals", "available": True}}

    def test_research_uses_configured_model_and_clamps_budget(self, server):
        with patch("src.agents.research_agent.run_research", return_value=dict(self.fake)) as m:
            server.run_research("nvda", max_tool_calls=99)
        kwargs = m.call_args.kwargs
        assert kwargs["model"] == "claude-haiku-5-5" and kwargs["max_tool_calls"] <= 8

    def test_scoring_disabled_by_default(self, server, monkeypatch):
        monkeypatch.setattr("config.settings.MCP_ALLOW_SCORING", False)
        assert "disabled" in server.score_ticker("NVDA")["error"]

    def test_errors_are_structured_not_raised(self, server):
        with patch("src.agents.research_agent.run_research", side_effect=RuntimeError("boom")):
            assert server.run_research("nvda") == {"error": "RuntimeError: boom"}

    def test_stray_prints_do_not_reach_stdout(self, server, capsys):
        def noisy(*a, **k):
            print("library noise")
            return dict(self.fake)
        with patch("src.agents.research_agent.run_research", side_effect=noisy):
            server.run_research("nvda")
        captured = capsys.readouterr()
        assert "library noise" not in captured.out and "library noise" in captured.err


class TestRegistration:
    def test_tools_registered_with_annotations(self, server):
        tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
        expected = {"get_new_plays", "get_open_positions", "get_exit_log", "get_performance",
                    "get_backtest_summary", "get_eval_results", "get_llm_spend", "list_research_runs",
                    "get_research_trace", "get_ticker_snapshot", "run_research", "score_ticker"}
        assert expected <= set(tools)
        assert tools["get_new_plays"].annotations.readOnlyHint is True
        assert tools["run_research"].annotations.readOnlyHint is False
        assert tools["get_new_plays"].inputSchema["properties"]["stream"]["enum"] == ["position", "swing", "both"]
        assert all(t.description for t in tools.values())

    def test_prompt_registered(self, server):
        prompts = asyncio.run(server.mcp.list_prompts())
        assert "demo_walkthrough" in {p.name for p in prompts}


def test_end_to_end_over_stdio():
    """Launch the real server process and talk MCP to it over stdio."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run() -> tuple[set, dict]:
        params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server.py")], cwd=str(ROOT))
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                names = {t.name for t in (await session.list_tools()).tools}
                res = await session.call_tool("score_ticker", {"ticker": "NVDA"})
                return names, json.loads(res.content[0].text)

    names, scored = asyncio.run(asyncio.wait_for(run(), timeout=60))
    assert "run_research" in names and "get_backtest_summary" in names
    assert "disabled" in scored["error"]   # default config: no spend over the wire


def test_position_backtest_summary_via_mcp(server, monkeypatch):
    fake = {"generated_at": "now", "config": {"gate": 7.0},
            "out_of_sample": {"n_decisions": 1, "signals": {"rules_score": {
                "gate": {"gated": {"n_trades": 3}, "random_null": {}, "p_value_vs_random": 0.5,
                         "calibration": [], "ic": {}},
                "top_k": {"k": 5}, "cross_sectional_ic": {"mean_ic": 0.01}}}},
            "in_sample": {"n_decisions": 0}}
    monkeypatch.setattr("src.backtest.position_runner.load_latest_position_summary", lambda: fake)
    out = server.get_backtest_summary(stream="position")
    assert out["stream"] == "position" and out["limitations"]
    assert out["out_of_sample"]["signals"]["rules_score"]["cross_sectional_ic"]["mean_ic"] == 0.01
