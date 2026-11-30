"""
tests/test_phase8.py
─────────────────────
Phase 8 — Claude client layer + eval suite.

Covers request construction, pricing, the local response cache, refusal /
truncation handling, telemetry rows, the Batch API runner, and the
deterministic eval graders. The API is never called.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def temp_env(tmp_path, monkeypatch):
    """Fresh DB and empty response cache for every test."""
    monkeypatch.setattr("config.settings.DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr("config.settings.LLM_CACHE_DIR", tmp_path / "cache")
    import importlib
    import src.utils.database as dbmod
    importlib.reload(dbmod)
    dbmod.init_db()
    yield dbmod


def fake_response(text: str = '{"score": 7, "breakdown": {}, "rationale": "r"}',
                  stop: str = "end_turn", model: str = "claude-opus-5-5",
                  thinking_first: bool = True) -> SimpleNamespace:
    content = []
    if thinking_first:
        content.append(SimpleNamespace(type="thinking", thinking=""))
    content.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(
        content=content, stop_reason=stop, model=model, _request_id="req_test",
        usage=SimpleNamespace(input_tokens=1000, output_tokens=500,
                              cache_read_input_tokens=0, cache_creation_input_tokens=0),
    )


# ── Client layer ───────────────────────────────────────────────────────────

class TestBase:
    def test_compute_cost_known_model(self):
        from src.agents.base import compute_cost
        assert compute_cost("claude-opus-5-5", 1_000_000, 1_000_000) == pytest.approx(24.0)
        assert compute_cost("claude-opus-5-5", 1_000_000, 0, batch=True) == pytest.approx(2.0)
        assert compute_cost("claude-haiku-5-5", 0, 0, cache_read_tokens=1_000_000) == pytest.approx(0.01)

    def test_build_params_caches_system_and_sets_schema(self):
        from src.agents.base import build_params
        p = build_params("hi", "sys", model="claude-haiku-5-5", effort="low", output_schema={"type": "object"})
        assert p["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert p["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}}
        assert "temperature" not in p

    def test_extract_text_skips_thinking(self):
        from src.agents.base import extract_text
        assert extract_text(fake_response("abc").content) == "abc"

    def test_call_claude_records_telemetry(self, temp_env):
        from src.agents import base
        with patch.object(base, "_send", return_value=fake_response()):
            out = base.call_claude("p", "s", agent="technical", context="eval")
        assert out["content"].startswith("{") and out["cost_usd"] > 0
        rows = temp_env.get_llm_calls(context="eval")
        assert len(rows) == 1 and rows[0]["status"] == "ok" and rows[0]["agent"] == "technical"

    def test_local_cache_makes_rerun_free(self, temp_env):
        from src.agents import base
        with patch.object(base, "_send", return_value=fake_response()) as send:
            first = base.call_claude("p", "s", use_cache=True)
            second = base.call_claude("p", "s", use_cache=True)
        assert send.call_count == 1
        assert second["from_cache"] and second["cost_usd"] == 0.0
        assert second["original_cost_usd"] == first["cost_usd"]

    def test_cache_key_differs_by_model(self):
        from src.agents.base import build_params, cache_key
        assert cache_key(build_params("p", model="claude-haiku-5-5")) != cache_key(build_params("p", model="claude-opus-5-5"))

    @pytest.mark.parametrize("stop,status", [("refusal", "refusal"), ("max_tokens", "max_tokens")])
    def test_refusal_and_truncation_raise(self, temp_env, stop, status):
        from src.agents import base
        with patch.object(base, "_send", return_value=fake_response(stop=stop)):
            with pytest.raises(base.ClaudeCallError) as e:
                base.call_claude("p", "s")
        assert e.value.status == status
        assert temp_env.get_llm_calls()[0]["status"] == status

    def test_parse_error_marks_telemetry(self, temp_env):
        from src.agents.base import parse_json_response
        cid = temp_env.insert_llm_call(model="m", status="ok")
        assert parse_json_response("nope", "t", call_id=cid) is None
        assert temp_env.get_llm_calls()[0]["status"] == "parse_error"

    def test_parse_rejects_non_object(self):
        from src.agents.base import parse_json_response
        assert parse_json_response("[1, 2]", "t") is None

    def test_technical_agent_end_to_end(self, temp_env):
        from src.agents import base, technical_agent
        with patch.object(base, "_send", return_value=fake_response()):
            out = technical_agent.score_technical("X", {"rsi_14": 55}, model="claude-haiku-5-5")
        assert out["score"] == 7.0 and out["model"] == "claude-opus-5-5"

    def test_technical_agent_validation_failure_flags_row(self, temp_env):
        from src.agents import base, technical_agent
        with patch.object(base, "_send", return_value=fake_response('{"score": 5}')):
            assert technical_agent.score_technical("X", {}) is None
        assert temp_env.get_llm_calls()[0]["status"] == "validation_error"


# ── Batch runner ───────────────────────────────────────────────────────────

class TestBatch:
    def _client(self, results):
        client = MagicMock()
        client.messages.batches.create.return_value = SimpleNamespace(id="b1", processing_status="ended")
        client.messages.batches.results.return_value = results
        return client

    def _ok(self, cid, text='{"score": 1}', stop="end_turn"):
        msg = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop,
                              model="claude-haiku-5-5",
                              usage=SimpleNamespace(input_tokens=100, output_tokens=100,
                                                    cache_read_input_tokens=0, cache_creation_input_tokens=0))
        return SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="succeeded", message=msg))

    def test_batch_prices_at_discount_and_caches(self, temp_env):
        from src.agents import batch
        from src.agents.base import build_params, compute_cost
        reqs = {"a": build_params("one", model="claude-haiku-5-5"), "b": build_params("two", model="claude-haiku-5-5")}
        err = SimpleNamespace(custom_id="b", result=SimpleNamespace(type="errored", error="x"))
        with patch.object(batch, "_get_client", return_value=self._client([self._ok("a"), err])):
            out = batch.run_batch(reqs, poll_seconds=0)
        assert out["a"]["cost_usd"] == compute_cost("claude-haiku-5-5", 100, 100, batch=True)
        assert out["b"]["status"] == "errored"
        # second run: 'a' served from cache, only 'b' submitted
        client = self._client([self._ok("b")])
        with patch.object(batch, "_get_client", return_value=client):
            out2 = batch.run_batch(reqs, poll_seconds=0)
        assert out2["a"]["from_cache"] and out2["b"]["content"]
        sent = client.messages.batches.create.call_args.kwargs["requests"]
        assert [r["custom_id"] for r in sent] == ["b"]

    def test_batch_flags_truncated(self, temp_env):
        from src.agents import batch
        from src.agents.base import build_params
        with patch.object(batch, "_get_client", return_value=self._client([self._ok("a", stop="max_tokens")])):
            out = batch.run_batch({"a": build_params("x")}, poll_seconds=0)
        assert out["a"]["status"] == "max_tokens"


# ── Eval graders ───────────────────────────────────────────────────────────

class TestChecks:
    inp = {"price": 100.0, "ema20": 97.3, "rsi_14": 58.21, "rel_volume": 1.82, "price_vs_20ema": 2.77}

    def test_grounded_rationale(self):
        from src.evals.checks import grounding_check
        r = grounding_check("Price is 2.77% above the 20 EMA (97.3) with RSI 58.2 and 1.82x volume.", self.inp)
        assert r["grounded"] and r["numbers_cited"] == 5   # 20 (EMA) is a rubric constant

    def test_ungrounded_number_detected(self):
        from src.evals.checks import grounding_check
        r = grounding_check("RSI is 71.4, overbought.", self.inp)
        assert not r["grounded"] and r["ungrounded"] == [71.4]

    def test_rubric_constants_allowed(self):
        from src.evals.checks import grounding_check
        assert grounding_check("RSI between 50 and 65 is healthy; above the 200 EMA.", self.inp)["grounded"]

    def test_negative_value_cited_as_magnitude(self):
        from src.evals.checks import grounding_check
        assert grounding_check("Price is 4.1% below its 200 EMA.", {"price_vs_200ema": -4.1})["grounded"]

    def test_range_not_read_as_negative(self):
        from src.evals.checks import extract_numbers, grounding_check
        assert extract_numbers("RSI in the 40-50 band") == [40.0, 50.0]
        assert grounding_check("RSI of 46.99 is in the 40-50 band; 65–75 is stretched.", {"rsi_14": 46.99})["grounded"]

    def test_regrade_uses_current_grader(self, monkeypatch):
        from src.evals import runner
        monkeypatch.setattr(runner, "load_dataset", lambda name: [{"id": "a", "input": {"rsi_14": 46.99}}])
        res = {"dataset": "d", "models": [{"items": [
            {"id": "a", "valid": True, "rationale": "RSI 46.99 in the 40-50 band", "grounded": False}]}]}
        assert runner.regrade(res)["models"][0]["grounded_rate"] == 1.0

    def test_rubric_agreement(self):
        from src.evals.checks import rubric_agreement
        r = rubric_agreement({"momentum": 8, "trend_alignment": 5}, {"momentum": 9, "trend_alignment": 2})
        assert r["mae"] == 2.0

    def test_consistency_gate_flip(self):
        from src.evals.checks import consistency
        assert consistency([6.4, 6.6, 6.5], 6.5)["gate_flip"] is True
        assert consistency([7, 7, 7], 6.5) == {"n": 3, "std": 0.0, "range": 0.0, "gate_flip": False}


class TestEvalRunner:
    items = [
        {"id": f"i{i}", "input": {"price": 100.0, "rsi_14": 50 + i}, "rules_breakdown": {"momentum": 9.0},
         "rules_score": 5.0 + i * 0.3, "forward_return": 0.01 * (i - 5)}
        for i in range(12)
    ]

    def test_evaluate_model_aggregates(self):
        from src.evals import runner
        outs = iter([None] + [
            {"score": 7.0, "breakdown": {"momentum": 8.0}, "rationale": f"RSI {50 + 1}",
             "cost_usd": 0.001, "original_cost_usd": 0.001, "original_latency_ms": 900.0}
        ] * 100)
        with patch.object(runner.technical_agent, "score_technical", side_effect=lambda *a, **k: next(outs)):
            res = runner.evaluate_model("claude-haiku-5-5", self.items, repeats=3, n_consistency=2)
        assert res["validity_rate"] == pytest.approx(11 / 12, abs=1e-3)
        assert res["rubric_mae"] == 1.0
        assert res["cost_per_call_usd"] == 0.001 and res["latency_p50_ms"] == 900.0

    def test_budget_stops_run(self):
        from src.evals import runner
        out = {"score": 7.0, "breakdown": {}, "rationale": "", "cost_usd": 1.0}
        with patch.object(runner.technical_agent, "score_technical", return_value=out) as m:
            res = runner.evaluate_model("m", self.items, repeats=1, n_consistency=0,
                                        budget={"spent": 0.0, "max": 2.0})
        assert m.call_count == 2 and res["stopped_early_budget"]

    def test_markdown_renders(self):
        from src.evals.runner import render_eval_markdown
        md = render_eval_markdown({
            "dataset": "d", "n_items": 1, "effort": "low", "n_consistency_items": 0, "repeats": 1,
            "spent_usd": 0.0, "rules_ic_vs_forward_return": {"ic": None},
            "models": [{"model": "m", "validity_rate": 1.0, "grounded_rate": 0.5, "rubric_mae": 1.2,
                        "gate_agreement_with_rules": 0.8, "consistency_mean_std": None,
                        "consistency_gate_flip_rate": None, "ic_vs_forward_return": {"ic": 0.1},
                        "cost_per_1k_calls_usd": 1.5, "latency_p50_ms": 800.0,
                        "items": [{"id": "x", "ungrounded_numbers": [9.9], "rationale": "r"}]}],
        })
        assert "| `m` | 100.0% | 50.0%" in md and "Ungrounded numbers" in md

    def test_frozen_dataset_is_valid(self):
        from src.evals.dataset import load_dataset
        items = load_dataset()
        assert len(items) >= 20
        assert all({"id", "input", "rules_breakdown", "rules_score", "forward_return"} <= set(i) for i in items)
        assert all(i["input"]["price"] == 100.0 for i in items)   # anonymised
