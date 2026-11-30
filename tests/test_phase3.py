"""
tests/test_phase3.py
─────────────────────
Phase 3 test suite — Claude agents.

All tests use mocked Claude API calls so no real API key is needed.
Tests verify: schema validation, null handling, score clamping,
cost tracking, error logging, and JSON fence stripping.
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.fundamentals_agent import score_fundamentals, _validate as fund_validate
from src.agents.technical_agent import score_technical, _validate as tech_validate
from src.agents.sentiment_agent import score_sentiment, _validate as sent_validate
from src.agents.macro_agent import score_macro, _validate as macro_validate
from src.agents.thesis_decay_agent import check_thesis_decay, _validate as decay_validate
from src.agents.base import parse_json_response


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
def mock_call_claude():
    """Patch call_claude so no real API calls are made."""
    with patch("src.agents.fundamentals_agent.call_claude") as m_fund, \
         patch("src.agents.technical_agent.call_claude")    as m_tech, \
         patch("src.agents.sentiment_agent.call_claude")    as m_sent, \
         patch("src.agents.macro_agent.call_claude")        as m_macro, \
         patch("src.agents.thesis_decay_agent.call_claude") as m_decay:
        yield {
            "fundamentals":  m_fund,
            "technical":     m_tech,
            "sentiment":     m_sent,
            "macro":         m_macro,
            "thesis_decay":  m_decay,
        }


def _api_response(content: str, cost: float = 0.002) -> dict:
    return {"content": content, "cost_usd": cost, "input_tokens": 100, "output_tokens": 50}


def _fund_json(**overrides) -> dict:
    base = {
        "score": 7.5,
        "breakdown": {
            "revenue_growth": 8.0,
            "margins": 7.0,
            "fcf_yield": 7.5,
            "debt_health": 8.0,
            "earnings_quality": 7.0,
        },
        "key_strengths": ["Strong FCF", "Revenue acceleration"],
        "key_risks": ["Valuation stretched"],
        "rationale": "Solid fundamentals with strong FCF generation.",
        "data_completeness": 9.0,
    }
    base.update(overrides)
    return base


def _tech_json(**overrides) -> dict:
    base = {
        "score": 7.0,
        "breakdown": {
            "trend_alignment": 8.0,
            "momentum": 7.0,
            "volume_confirmation": 6.5,
            "setup_quality": 7.5,
        },
        "setup_type": "breakout",
        "entry_zone": "150-152",
        "invalidation_level": "145",
        "rationale": "Clean breakout above resistance on above-average volume.",
        "data_completeness": 8.0,
    }
    base.update(overrides)
    return base


def _sent_json(**overrides) -> dict:
    base = {
        "score": 6.5,
        "breakdown": {
            "reddit_signal_quality": 7.0,
            "news_tone": 6.5,
            "crowd_conviction": 6.0,
        },
        "signal_type": "informed",
        "risk_flags": [],
        "rationale": "Positive but not euphoric sentiment with quality DD present.",
        "data_completeness": 7.0,
    }
    base.update(overrides)
    return base


def _macro_json(**overrides) -> dict:
    base = {
        "score": 7.5,
        "breakdown": {
            "sector_momentum": 8.0,
            "macro_tailwinds": 7.5,
            "institutional_flow": 7.0,
            "relative_strength": 7.5,
        },
        "key_themes": ["AI infrastructure capex cycle"],
        "headwinds": ["Rate uncertainty"],
        "rationale": "Sector in strong uptrend with institutional accumulation.",
        "data_completeness": 8.0,
    }
    base.update(overrides)
    return base


def _decay_json(**overrides) -> dict:
    base = {
        "thesis_intact": True,
        "confidence": 8.0,
        "decay_signals": [],
        "supporting_signals": ["Revenue growth still accelerating"],
        "recommendation": "hold",
        "rationale": "Original thesis intact; no material deterioration.",
    }
    base.update(overrides)
    return base


SAMPLE_DATA = {"revenue_growth_pct": 25.0, "gross_margin_pct": 65.0}


# ── base.py — parse_json_response ──────────────────────────────────────────

class TestParseJsonResponse:
    def test_clean_json(self):
        raw = '{"score": 7.5}'
        result = parse_json_response(raw, "test")
        assert result == {"score": 7.5}

    def test_strips_markdown_fence(self):
        raw = '```json\n{"score": 7.5}\n```'
        result = parse_json_response(raw, "test")
        assert result == {"score": 7.5}

    def test_strips_plain_fence(self):
        raw = '```\n{"score": 7.5}\n```'
        result = parse_json_response(raw, "test")
        assert result == {"score": 7.5}

    def test_returns_none_on_invalid_json(self):
        result = parse_json_response("not json at all", "test")
        assert result is None


# ── Fundamentals agent ─────────────────────────────────────────────────────

class TestFundamentalsAgent:
    def test_happy_path_returns_score(self, mock_call_claude):
        mock_call_claude["fundamentals"].return_value = _api_response(
            json.dumps(_fund_json())
        )
        result = score_fundamentals("NVDA", SAMPLE_DATA)
        assert result is not None
        assert result["score"] == 7.5
        assert "cost_usd" in result
        assert result["cost_usd"] == 0.002

    def test_score_clamped_above_10(self, mock_call_claude):
        mock_call_claude["fundamentals"].return_value = _api_response(
            json.dumps(_fund_json(score=15.0))
        )
        result = score_fundamentals("NVDA", SAMPLE_DATA)
        assert result["score"] == 10.0

    def test_score_clamped_below_0(self, mock_call_claude):
        mock_call_claude["fundamentals"].return_value = _api_response(
            json.dumps(_fund_json(score=-3.0))
        )
        result = score_fundamentals("NVDA", SAMPLE_DATA)
        assert result["score"] == 0.0

    def test_null_fields_allowed(self, mock_call_claude):
        data = _fund_json()
        data["data_completeness"] = None
        data["key_strengths"] = None
        mock_call_claude["fundamentals"].return_value = _api_response(json.dumps(data))
        result = score_fundamentals("NVDA", SAMPLE_DATA)
        assert result is not None

    def test_api_error_returns_none(self, mock_call_claude):
        mock_call_claude["fundamentals"].side_effect = Exception("API timeout")
        result = score_fundamentals("NVDA", SAMPLE_DATA)
        assert result is None

    def test_missing_required_key_returns_none(self, mock_call_claude):
        bad = _fund_json()
        del bad["score"]
        mock_call_claude["fundamentals"].return_value = _api_response(json.dumps(bad))
        result = score_fundamentals("NVDA", SAMPLE_DATA)
        assert result is None

    def test_invalid_json_returns_none(self, mock_call_claude):
        mock_call_claude["fundamentals"].return_value = _api_response("not json")
        result = score_fundamentals("NVDA", SAMPLE_DATA)
        assert result is None

    def test_markdown_fence_is_handled(self, mock_call_claude):
        fenced = f"```json\n{json.dumps(_fund_json())}\n```"
        mock_call_claude["fundamentals"].return_value = _api_response(fenced)
        result = score_fundamentals("NVDA", SAMPLE_DATA)
        assert result is not None
        assert result["score"] == 7.5

    def test_breakdown_sub_scores_clamped(self, mock_call_claude):
        data = _fund_json()
        data["breakdown"]["revenue_growth"] = 12.0
        mock_call_claude["fundamentals"].return_value = _api_response(json.dumps(data))
        result = score_fundamentals("NVDA", SAMPLE_DATA)
        assert result["breakdown"]["revenue_growth"] == 10.0


# ── Technical agent ────────────────────────────────────────────────────────

class TestTechnicalAgent:
    def test_happy_path(self, mock_call_claude):
        mock_call_claude["technical"].return_value = _api_response(
            json.dumps(_tech_json())
        )
        result = score_technical("TSLA", SAMPLE_DATA)
        assert result["score"] == 7.0
        assert result["setup_type"] == "breakout"

    def test_invalid_setup_type_set_to_none(self, mock_call_claude):
        mock_call_claude["technical"].return_value = _api_response(
            json.dumps(_tech_json(setup_type="flying_wedge"))
        )
        result = score_technical("TSLA", SAMPLE_DATA)
        assert result["setup_type"] is None

    def test_valid_setup_types_accepted(self, mock_call_claude):
        for stype in ("breakout", "pullback", "range", "breakdown"):
            mock_call_claude["technical"].return_value = _api_response(
                json.dumps(_tech_json(setup_type=stype))
            )
            result = score_technical("TSLA", SAMPLE_DATA)
            assert result["setup_type"] == stype

    def test_api_error_returns_none(self, mock_call_claude):
        mock_call_claude["technical"].side_effect = RuntimeError("network error")
        result = score_technical("TSLA", SAMPLE_DATA)
        assert result is None

    def test_cost_attached(self, mock_call_claude):
        mock_call_claude["technical"].return_value = _api_response(
            json.dumps(_tech_json()), cost=0.005
        )
        result = score_technical("TSLA", SAMPLE_DATA)
        assert result["cost_usd"] == 0.005


# ── Sentiment agent ────────────────────────────────────────────────────────

class TestSentimentAgent:
    def test_happy_path(self, mock_call_claude):
        mock_call_claude["sentiment"].return_value = _api_response(
            json.dumps(_sent_json())
        )
        result = score_sentiment("AMD", SAMPLE_DATA)
        assert result["score"] == 6.5
        assert result["signal_type"] == "informed"

    def test_invalid_signal_type_set_to_mixed(self, mock_call_claude):
        mock_call_claude["sentiment"].return_value = _api_response(
            json.dumps(_sent_json(signal_type="unknown_type"))
        )
        result = score_sentiment("AMD", SAMPLE_DATA)
        assert result["signal_type"] == "mixed"

    def test_valid_signal_types_accepted(self, mock_call_claude):
        for stype in ("informed", "retail_fomo", "mixed", "institutional_leak", "noise"):
            mock_call_claude["sentiment"].return_value = _api_response(
                json.dumps(_sent_json(signal_type=stype))
            )
            result = score_sentiment("AMD", SAMPLE_DATA)
            assert result["signal_type"] == stype

    def test_risk_flags_default_to_empty_list(self, mock_call_claude):
        data = _sent_json()
        del data["risk_flags"]
        mock_call_claude["sentiment"].return_value = _api_response(json.dumps(data))
        result = score_sentiment("AMD", SAMPLE_DATA)
        assert result["risk_flags"] == []

    def test_api_error_returns_none(self, mock_call_claude):
        mock_call_claude["sentiment"].side_effect = Exception("timeout")
        result = score_sentiment("AMD", SAMPLE_DATA)
        assert result is None


# ── Macro agent ────────────────────────────────────────────────────────────

class TestMacroAgent:
    def test_happy_path(self, mock_call_claude):
        mock_call_claude["macro"].return_value = _api_response(
            json.dumps(_macro_json())
        )
        result = score_macro("NVDA", SAMPLE_DATA)
        assert result["score"] == 7.5
        assert "AI infrastructure capex cycle" in result["key_themes"]

    def test_headwinds_default_to_empty_list(self, mock_call_claude):
        data = _macro_json()
        del data["headwinds"]
        mock_call_claude["macro"].return_value = _api_response(json.dumps(data))
        result = score_macro("NVDA", SAMPLE_DATA)
        assert result["headwinds"] == []

    def test_api_error_returns_none(self, mock_call_claude):
        mock_call_claude["macro"].side_effect = Exception("rate limit")
        result = score_macro("NVDA", SAMPLE_DATA)
        assert result is None

    def test_missing_rationale_returns_none(self, mock_call_claude):
        data = _macro_json()
        del data["rationale"]
        mock_call_claude["macro"].return_value = _api_response(json.dumps(data))
        result = score_macro("NVDA", SAMPLE_DATA)
        assert result is None


# ── Thesis decay agent ─────────────────────────────────────────────────────

class TestThesisDecayAgent:
    def _call(self, mock_call_claude, response_dict):
        mock_call_claude["thesis_decay"].return_value = _api_response(
            json.dumps(response_dict)
        )
        return check_thesis_decay(
            ticker="NVDA",
            thesis="AI infra cycle intact; margins expanding.",
            entry_date="2026-06-01",
            days_held=41,
            entry_price=900.0,
            current_price=960.0,
            current_data=SAMPLE_DATA,
        )

    def test_hold_recommendation(self, mock_call_claude):
        result = self._call(mock_call_claude, _decay_json())
        assert result["thesis_intact"] is True
        assert result["recommendation"] == "hold"

    def test_exit_recommendation(self, mock_call_claude):
        result = self._call(
            mock_call_claude,
            _decay_json(thesis_intact=False, recommendation="exit",
                        decay_signals=["Revenue missed 3 quarters"])
        )
        assert result["thesis_intact"] is False
        assert result["recommendation"] == "exit"

    def test_invalid_recommendation_returns_none(self, mock_call_claude):
        result = self._call(
            mock_call_claude,
            _decay_json(recommendation="buy_more")
        )
        assert result is None

    def test_string_true_coerced_to_bool(self, mock_call_claude):
        result = self._call(mock_call_claude, _decay_json(thesis_intact="true"))
        assert result["thesis_intact"] is True

    def test_string_false_coerced_to_bool(self, mock_call_claude):
        result = self._call(mock_call_claude, _decay_json(thesis_intact="false"))
        assert result["thesis_intact"] is False

    def test_confidence_clamped(self, mock_call_claude):
        result = self._call(mock_call_claude, _decay_json(confidence=15.0))
        assert result["confidence"] == 10.0

    def test_api_error_returns_none(self, mock_call_claude):
        mock_call_claude["thesis_decay"].side_effect = Exception("API down")
        result = check_thesis_decay(
            ticker="NVDA",
            thesis="thesis",
            entry_date="2026-06-01",
            days_held=10,
            entry_price=900.0,
            current_price=920.0,
            current_data={},
        )
        assert result is None

    def test_cost_attached(self, mock_call_claude):
        mock_call_claude["thesis_decay"].return_value = _api_response(
            json.dumps(_decay_json()), cost=0.003
        )
        result = check_thesis_decay(
            ticker="NVDA",
            thesis="thesis",
            entry_date="2026-06-01",
            days_held=10,
            entry_price=900.0,
            current_price=920.0,
            current_data={},
        )
        assert result["cost_usd"] == 0.003

    def test_decay_signals_default_to_empty_list(self, mock_call_claude):
        data = _decay_json()
        del data["decay_signals"]
        result = self._call(mock_call_claude, data)
        assert result["decay_signals"] == []
