"""
tests/test_phase9.py
─────────────────────
Phase 9 — Research agent + observability.

The agent loop is driven by scripted responses (no API calls): verifies tool
dispatch, evidence ids, the step budget, citation validation, mock-data
withholding, trace logging and telemetry.
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr("config.settings.DB_PATH", tmp_path / "test.db")
    import importlib
    import src.utils.database as dbmod
    importlib.reload(dbmod)
    dbmod.init_db()
    yield dbmod


def _usage():
    return SimpleNamespace(input_tokens=2000, output_tokens=300,
                           cache_read_input_tokens=0, cache_creation_input_tokens=0)


def tool_turn(*calls: tuple[str, dict]) -> SimpleNamespace:
    content = [SimpleNamespace(type="thinking", thinking="")]
    content += [SimpleNamespace(type="tool_use", id=f"tu_{i}_{name}", name=name, input=args)
                for i, (name, args) in enumerate(calls)]
    return SimpleNamespace(content=content, stop_reason="tool_use", model="claude-opus-5-5",
                           usage=_usage(), _request_id="r")


def memo(ids=("E1",)) -> dict:
    return {"stance": "supportive", "confidence": "medium", "summary": "s",
            "key_points": [{"claim": "trend up", "evidence_ids": list(ids)}],
            "risks": [{"claim": "news unknown", "evidence_ids": list(ids)}],
            "data_gaps": ["news"], "invalidation": None}


TOOLS = {
    "get_technicals": lambda: {"available": True, "rsi_14": 58.0},
    "get_price_performance": lambda window_days: {"available": True, "total_return_pct": 4.2},
    "get_fundamentals": lambda: {"available": False, "reason": "withheld"},
    "get_insider_activity": lambda: {"available": True, "buy_count": 0},
    "get_recent_news": lambda: {"available": False, "reason": "withheld"},
    "get_system_scores": lambda: {"available": True},
}


def run(script, **kw):
    from src.agents import research_agent
    with patch.object(research_agent, "_send", side_effect=script) as send:
        res = research_agent.run_research("nvda", tools_impl=TOOLS, **kw)
    return res, send


class TestResearchAgent:
    def test_happy_path(self, temp_db):
        res, _ = run([tool_turn(("get_technicals", {}), ("get_price_performance", {"window_days": 20})),
                      tool_turn(("submit_memo", memo(("E1", "E2"))))])
        assert res["status"] == "ok" and res["ticker"] == "NVDA"
        assert set(res["evidence"]) == {"E1", "E2"} and res["tool_calls"] == 2
        assert res["citations"]["valid"]
        assert res["cost_usd"] > 0

    def test_tool_results_carry_evidence_ids(self):
        res, send = run([tool_turn(("get_technicals", {})), tool_turn(("submit_memo", memo()))])
        # messages: [user prompt, assistant turn 1, user tool results, ...]
        tool_result = send.call_args_list[1].args[0]["messages"][2]["content"][0]
        assert tool_result["type"] == "tool_result" and '"evidence_id": "E1"' in tool_result["content"]

    def test_assistant_content_passed_back_unmodified(self):
        script = [tool_turn(("get_technicals", {})), tool_turn(("submit_memo", memo()))]
        _, send = run(list(script))
        assistant = send.call_args_list[1].args[0]["messages"][1]
        assert assistant["role"] == "assistant" and assistant["content"][0].type == "thinking"

    def test_budget_enforced(self):
        res, _ = run([tool_turn(*[("get_technicals", {})] * 3),
                      tool_turn(("submit_memo", memo()))], max_tool_calls=2)
        assert res["tool_calls"] == 2 and set(res["evidence"]) == {"E1", "E2"}

    def test_invalid_citations_detected(self):
        bad = memo(("E9",))
        bad["key_points"].append({"claim": "uncited", "evidence_ids": []})
        res, _ = run([tool_turn(("get_technicals", {})), tool_turn(("submit_memo", bad))])
        c = res["citations"]
        assert not c["valid"] and c["unknown_ids"] == ["E9"] and c["uncited_claims"] == ["uncited"]

    def test_citing_unavailable_evidence_flagged(self):
        res, _ = run([tool_turn(("get_fundamentals", {})), tool_turn(("submit_memo", memo(("E1",))))])
        assert res["citations"]["cites_unavailable"] == ["E1"]

    def test_nudges_once_then_gives_up(self):
        text_only = SimpleNamespace(content=[SimpleNamespace(type="text", text="memo as text")],
                                    stop_reason="end_turn", model="claude-opus-5-5", usage=_usage())
        res, send = run([text_only, text_only])
        assert res["status"] == "no_memo" and send.call_count == 2

    def test_api_error(self):
        res, _ = run(RuntimeError("down"))
        assert res["status"] == "error" and "down" in res["error"]

    def test_tool_exception_becomes_unavailable(self):
        tools = {**TOOLS, "get_technicals": lambda: 1 / 0}
        from src.agents import research_agent
        with patch.object(research_agent, "_send",
                          side_effect=[tool_turn(("get_technicals", {})), tool_turn(("submit_memo", memo()))]):
            res = research_agent.run_research("x", tools_impl=tools)
        assert res["evidence"]["E1"]["available"] is False

    def test_traces_and_telemetry_written(self, temp_db):
        res, _ = run([tool_turn(("get_technicals", {})), tool_turn(("submit_memo", memo()))])
        events = [r["event_type"] for r in temp_db.get_agent_traces(res["run_id"])]
        assert events == ["tool_call", "tool_result", "memo"]
        calls = temp_db.get_llm_calls(context="research")
        assert len(calls) == 2 and all(c["agent"] == "research" for c in calls)

    def test_markdown_render(self):
        from src.agents.research_agent import memo_to_markdown
        res, _ = run([tool_turn(("get_technicals", {})), tool_turn(("submit_memo", memo()))])
        md = memo_to_markdown(res)
        assert "Stance:** supportive" in md and "[E1]" in md and "all valid" in md

    def test_tool_schemas_are_strict(self):
        from src.agents.research_agent import TOOLS as SCHEMAS
        for t in SCHEMAS:
            assert t["strict"] is True
            assert t["input_schema"]["additionalProperties"] is False


class TestMockWithholding:
    def test_fundamentals_mock_withheld(self, monkeypatch):
        from src.agents import research_agent
        monkeypatch.setattr("src.data.fmp_collector.FMP_API_KEY", "")
        assert research_agent._fundamentals("AAPL")["available"] is False

    def test_news_mock_withheld(self, monkeypatch):
        from src.agents import research_agent
        monkeypatch.setattr("src.data.news_collector.NEWS_API_KEY", "")
        monkeypatch.setattr("src.data.nimble_collector.search_nimble", lambda *a, **k: [])
        assert research_agent._news("AAPL")["available"] is False


class TestObservabilityQueries:
    def test_llm_calls_filter_and_order(self, temp_db):
        temp_db.insert_llm_call(model="a", status="ok", context="live")
        temp_db.insert_llm_call(model="b", status="parse_error", context="eval")
        assert [r["model"] for r in temp_db.get_llm_calls(context="eval")] == ["b"]
        assert len(temp_db.get_llm_calls()) == 2

    def test_error_message_truncated(self, temp_db):
        temp_db.insert_llm_call(model="a", status="api_error", error_message="x" * 2000)
        assert len(temp_db.get_llm_calls()[0]["error_message"]) == 500


class TestSocialTool:
    def test_social_mock_withheld(self, monkeypatch):
        from src.agents import research_agent
        monkeypatch.setattr("src.data.stocktwits_collector.get_stocktwits_messages",
                            lambda t: ([{"mock": True}], {"source": "mock"}))
        assert research_agent._social("NVDA")["available"] is False

    def test_social_tool_registered(self):
        from src.agents.research_agent import TOOLS as SCHEMAS, _dispatch
        assert "get_social_sentiment" in {t["name"] for t in SCHEMAS}
        assert "get_social_sentiment" in _dispatch("NVDA")
