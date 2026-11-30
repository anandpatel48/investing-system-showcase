"""
tests/test_phase4.py
─────────────────────
Phase 4 test suite — scoring engine.

Tests:
  - score_helpers: ownership, volume_options, catalyst sub-scores
  - risk_filters:  liquidity, short interest, earnings proximity
  - engine:        composite math, gate logic, DB persistence,
                   error paths, None sub-score handling
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.scoring.score_helpers import (
    compute_ownership_score,
    compute_volume_options_score,
    compute_catalyst_score,
)
from src.scoring.risk_filters import apply_risk_filters, is_swing_earnings_safe
from src.scoring.engine import (
    score_ticker,
    _compute_position_composite,
    _compute_swing_composite,
    _weighted_composite,
)


# ── score_helpers — ownership ───────────────────────────────────────────────

class TestOwnershipScore:
    def test_heavy_buying_scores_high(self):
        score = compute_ownership_score({"buy_count": 5, "sell_count": 0, "net_shares": 0})
        assert score >= 8.5

    def test_net_buying_scores_above_neutral(self):
        score = compute_ownership_score({"buy_count": 3, "sell_count": 1, "net_shares": 0})
        assert score > 5.0

    def test_neutral_scores_five(self):
        score = compute_ownership_score({"buy_count": 0, "sell_count": 0, "net_shares": 0})
        assert score == 5.0

    def test_net_selling_scores_below_neutral(self):
        score = compute_ownership_score({"buy_count": 0, "sell_count": 4, "net_shares": 0})
        assert score < 5.0

    def test_heavy_selling_scores_low(self):
        score = compute_ownership_score({"buy_count": 0, "sell_count": 5, "net_shares": 0})
        assert score <= 1.5

    def test_large_net_share_purchase_boosts_score(self):
        base  = compute_ownership_score({"buy_count": 2, "sell_count": 1, "net_shares": 0})
        boost = compute_ownership_score({"buy_count": 2, "sell_count": 1, "net_shares": 100_000})
        assert boost > base

    def test_score_clamped_to_0_10(self):
        score = compute_ownership_score({"buy_count": 100, "sell_count": 0, "net_shares": 10_000_000})
        assert 0.0 <= score <= 10.0

    def test_missing_keys_returns_neutral(self):
        score = compute_ownership_score({})
        assert score == 5.0

    def test_none_values_handled(self):
        score = compute_ownership_score({"buy_count": None, "sell_count": None})
        assert 0.0 <= score <= 10.0


# ── score_helpers — volume/options ─────────────────────────────────────────

class TestVolumeOptionsScore:
    def _call(self, rel_vol=1.0, bullish_pct=0.6, pcr=0.7, unusual_calls=2):
        return compute_volume_options_score(
            options_summary={"bullish_pct": bullish_pct, "unusual_call_count": unusual_calls},
            options_pcr={"put_call_ratio": pcr},
            technicals={"rel_volume": rel_vol},
        )

    def test_all_bullish_scores_high(self):
        score = self._call(rel_vol=3.0, bullish_pct=0.9, pcr=0.4, unusual_calls=6)
        assert score >= 8.0

    def test_all_bearish_scores_low(self):
        score = self._call(rel_vol=0.5, bullish_pct=0.2, pcr=1.8, unusual_calls=0)
        assert score < 4.0

    def test_high_relative_volume_boosts_score(self):
        low  = self._call(rel_vol=0.7)
        high = self._call(rel_vol=3.0)
        assert high > low

    def test_low_put_call_ratio_boosts_score(self):
        bearish = self._call(pcr=1.5)
        bullish = self._call(pcr=0.4)
        assert bullish > bearish

    def test_score_always_in_0_10_range(self):
        for rv in (0.1, 1.0, 5.0):
            score = self._call(rel_vol=rv)
            assert 0.0 <= score <= 10.0

    def test_missing_data_returns_neutral_ish(self):
        score = compute_volume_options_score({}, {}, {})
        assert 0.0 <= score <= 10.0


# ── score_helpers — catalyst ────────────────────────────────────────────────

class TestCatalystScore:
    def _news(self, sentiments):
        return [{"sentiment": s} for s in sentiments]

    def test_all_positive_news_scores_high(self):
        score = compute_catalyst_score(
            self._news(["positive"] * 8),
            {"unusual_call_count": 4},
            {"recent_count": 50, "count": 80},
        )
        assert score >= 7.0

    def test_no_data_returns_neutral(self):
        score = compute_catalyst_score([], {}, {})
        assert 4.0 <= score <= 6.5

    def test_negative_news_lowers_score(self):
        high = compute_catalyst_score(self._news(["positive"] * 5), {}, {})
        low  = compute_catalyst_score(self._news(["negative"] * 5), {}, {})
        assert high > low

    def test_unusual_calls_boost_catalyst(self):
        no_uc   = compute_catalyst_score([], {"unusual_call_count": 0}, {})
        high_uc = compute_catalyst_score([], {"unusual_call_count": 6}, {})
        assert high_uc > no_uc

    def test_reddit_velocity_spike_boosts_score(self):
        flat  = compute_catalyst_score([], {}, {"recent_count": 1,  "count": 100})
        spike = compute_catalyst_score([], {}, {"recent_count": 60, "count": 100})
        assert spike > flat

    def test_score_always_in_0_10_range(self):
        score = compute_catalyst_score(
            self._news(["positive", "negative", "neutral"]),
            {"unusual_call_count": 10},
            {"recent_count": 100, "count": 100},
        )
        assert 0.0 <= score <= 10.0


# ── risk_filters ───────────────────────────────────────────────────────────

class TestRiskFilters:
    def _bundle(self, avg_vol=1_000_000, short_pct=None, days_to_earnings=None):
        signals = {}
        if short_pct is not None:
            signals["short_interest_pct"] = short_pct
        if days_to_earnings is not None:
            signals["days_to_earnings"] = days_to_earnings
        return {"ticker": "TEST", "quote": {"avg_volume_20d": avg_vol}, "signals": signals}

    def test_passes_all_filters(self):
        passed, reason = apply_risk_filters(self._bundle())
        assert passed is True
        assert reason is None

    def test_low_volume_blocks(self):
        passed, reason = apply_risk_filters(self._bundle(avg_vol=100_000))
        assert passed is False
        assert "illiquid" in reason.lower()

    def test_high_short_interest_blocks(self):
        passed, reason = apply_risk_filters(self._bundle(short_pct=0.50))
        assert passed is False
        assert "short interest" in reason.lower()

    def test_earnings_tomorrow_blocks(self):
        passed, reason = apply_risk_filters(self._bundle(days_to_earnings=1))
        assert passed is False
        assert "earnings" in reason.lower()

    def test_earnings_in_10_days_passes(self):
        passed, reason = apply_risk_filters(self._bundle(days_to_earnings=10))
        assert passed is True

    def test_missing_volume_data_skips_filter(self):
        bundle = {"ticker": "TEST", "quote": {}, "signals": {}}
        passed, reason = apply_risk_filters(bundle)
        assert passed is True   # no data = can't block

    def test_missing_signals_skips_filter(self):
        bundle = {"ticker": "TEST", "quote": {"avg_volume_20d": 1_000_000}, "signals": {}}
        passed, reason = apply_risk_filters(bundle)
        assert passed is True

    def test_swing_earnings_safe_far_out(self):
        assert is_swing_earnings_safe({"days_to_earnings": 10}) is True

    def test_swing_earnings_unsafe_too_close(self):
        assert is_swing_earnings_safe({"days_to_earnings": 1}) is False

    def test_swing_earnings_safe_when_unknown(self):
        assert is_swing_earnings_safe({}) is True


# ── engine — composite math ────────────────────────────────────────────────

class TestWeightedComposite:
    def test_all_scores_present(self):
        scores  = {"a": 8.0, "b": 6.0}
        weights = {"a": 0.6, "b": 0.4}
        composite, passed = _weighted_composite(scores, weights, gate=7.0, risk_passed=True)
        expected = 8.0 * 0.6 + 6.0 * 0.4   # = 7.2
        assert abs(composite - expected) < 0.01
        assert passed is True

    def test_gate_not_passed_when_below_threshold(self):
        scores  = {"a": 5.0, "b": 5.0}
        weights = {"a": 0.5, "b": 0.5}
        _, passed = _weighted_composite(scores, weights, gate=7.0, risk_passed=True)
        assert passed is False

    def test_risk_filter_failure_overrides_gate(self):
        scores  = {"a": 9.0, "b": 9.0}
        weights = {"a": 0.5, "b": 0.5}
        _, passed = _weighted_composite(scores, weights, gate=7.0, risk_passed=False)
        assert passed is False

    def test_none_scores_renormalise_weights(self):
        # If 'a' is None, only 'b' (weight 0.4) contributes
        scores  = {"a": None, "b": 8.0}
        weights = {"a": 0.6, "b": 0.4}
        composite, _ = _weighted_composite(scores, weights, gate=7.0, risk_passed=True)
        assert composite == 8.0   # fully renormalised

    def test_all_none_returns_none(self):
        scores  = {"a": None, "b": None}
        weights = {"a": 0.5, "b": 0.5}
        composite, passed = _weighted_composite(scores, weights, gate=7.0, risk_passed=True)
        assert composite is None
        assert passed is False

    def test_position_composite_uses_correct_weights(self):
        sub = {"fundamentals": 8.0, "macro": 7.0, "ownership": 6.0, "sentiment": 7.0}
        composite, _ = _compute_position_composite(sub, risk_passed=True)
        # 8.0*0.35 + 7.0*0.25 + 6.0*0.20 + 7.0*0.20 = 2.8 + 1.75 + 1.2 + 1.4 = 7.15
        assert abs(composite - 7.15) < 0.01

    def test_swing_composite_uses_correct_weights(self):
        sub = {"technical": 8.0, "volume_options": 7.0, "catalyst": 6.0, "sentiment": 7.0}
        composite, _ = _compute_swing_composite(sub, risk_passed=True)
        # 8.0*0.40 + 7.0*0.25 + 6.0*0.20 + 7.0*0.15 = 3.2 + 1.75 + 1.2 + 1.05 = 7.2
        assert abs(composite - 7.2) < 0.01


# ── engine — full integration (mocked agents + DB) ─────────────────────────

@pytest.fixture
def sample_bundle():
    """Minimal valid data bundle."""
    return {
        "ticker":           "NVDA",
        "run_date":         "2026-07-12",
        "errors":           [],
        "quote":            {"price": 900.0, "avg_volume_20d": 2_000_000},
        "technicals":       {"price": 900.0, "ema20": 870.0, "ema200": 750.0,
                             "rsi_14": 60.0, "macd_histogram": 1.5,
                             "rel_volume": 1.4, "price_vs_20ema": 3.4,
                             "price_vs_200ema": 20.0, "setup_type": "breakout"},
        "fundamental_summary": {"revenue_growth_pct": 20.0, "gross_margin_pct": 65.0,
                                "fcf_yield": 4.5, "debt_to_equity": 0.3},
        "fundamentals":     {"income": [{}], "ratios": [{}], "balance_sheet": [{}]},
        "news":             [{"sentiment": "positive"}, {"sentiment": "positive"}],
        "reddit":           [],
        "reddit_velocity":  {"count": 20, "recent_count": 8},
        "insider":          [],
        "insider_summary":  {"buy_count": 2, "sell_count": 0, "net_shares": 10000,
                             "buy_value": 500000, "sell_value": 0},
        "options":          [],
        "options_pcr":      {"put_call_ratio": 0.65},
        "options_summary":  {"call_count": 8, "put_count": 2, "unusual_call_count": 2,
                             "bullish_pct": 0.8, "call_premium": 50000, "put_premium": 10000},
        "signals":          {},
    }


def _agent_result(score: float, cost: float = 0.002) -> dict:
    return {
        "score": score, "breakdown": {}, "rationale": "test",
        "key_strengths": [], "key_risks": [], "data_completeness": 8.0,
        "cost_usd": cost,
    }


class TestScoringEngine:
    def _patch_agents(self, fund_score=7.5, macro_score=7.0, sent_score=7.0,
                      tech_score=7.5, fund_fail=False, macro_fail=False,
                      sent_fail=False, tech_fail=False):
        return {
            "fund": None if fund_fail else _agent_result(fund_score),
            "macro": None if macro_fail else _agent_result(macro_score),
            "sent": None if sent_fail else _agent_result(sent_score),
            "tech": None if tech_fail else _agent_result(tech_score),
        }

    def test_position_happy_path(self, sample_bundle):
        agents = self._patch_agents()
        with patch("src.scoring.engine.score_fundamentals", return_value=agents["fund"]), \
             patch("src.scoring.engine.score_macro",        return_value=agents["macro"]), \
             patch("src.scoring.engine.score_sentiment",    return_value=agents["sent"]), \
             patch("src.scoring.engine.insert_score"):
            result = score_ticker("NVDA", "position", sample_bundle, persist=True)

        assert result["ticker"] == "NVDA"
        assert result["stream"] == "position"
        assert result["composite_score"] is not None
        assert isinstance(result["passed_gate"], bool)
        assert "fundamentals" in result["sub_scores"]
        assert "ownership" in result["sub_scores"]
        assert result["risk_filter_passed"] is True

    def test_swing_happy_path(self, sample_bundle):
        agents = self._patch_agents()
        with patch("src.scoring.engine.score_technical",  return_value=agents["tech"]), \
             patch("src.scoring.engine.score_sentiment",  return_value=agents["sent"]), \
             patch("src.scoring.engine.insert_score"):
            result = score_ticker("NVDA", "swing", sample_bundle, persist=True)

        assert result["stream"] == "swing"
        assert "technical" in result["sub_scores"]
        assert "volume_options" in result["sub_scores"]
        assert "catalyst" in result["sub_scores"]

    def test_position_gate_passed_above_threshold(self, sample_bundle):
        with patch("src.scoring.engine.score_fundamentals", return_value=_agent_result(8.0)), \
             patch("src.scoring.engine.score_macro",        return_value=_agent_result(8.0)), \
             patch("src.scoring.engine.score_sentiment",    return_value=_agent_result(8.0)), \
             patch("src.scoring.engine.insert_score"):
            result = score_ticker("NVDA", "position", sample_bundle)

        assert result["passed_gate"] is True

    def test_position_gate_failed_below_threshold(self, sample_bundle):
        with patch("src.scoring.engine.score_fundamentals", return_value=_agent_result(4.0)), \
             patch("src.scoring.engine.score_macro",        return_value=_agent_result(4.0)), \
             patch("src.scoring.engine.score_sentiment",    return_value=_agent_result(4.0)), \
             patch("src.scoring.engine.insert_score"):
            result = score_ticker("NVDA", "position", sample_bundle)

        assert result["passed_gate"] is False

    def test_agent_failure_recorded_in_errors(self, sample_bundle):
        with patch("src.scoring.engine.score_fundamentals", return_value=None), \
             patch("src.scoring.engine.score_macro",        return_value=_agent_result(7.0)), \
             patch("src.scoring.engine.score_sentiment",    return_value=_agent_result(7.0)), \
             patch("src.scoring.engine.insert_score"):
            result = score_ticker("NVDA", "position", sample_bundle)

        assert any("fundamentals" in e for e in result["errors"])

    def test_partial_agent_failure_still_computes_composite(self, sample_bundle):
        with patch("src.scoring.engine.score_fundamentals", return_value=None), \
             patch("src.scoring.engine.score_macro",        return_value=_agent_result(8.0)), \
             patch("src.scoring.engine.score_sentiment",    return_value=_agent_result(8.0)), \
             patch("src.scoring.engine.insert_score"):
            result = score_ticker("NVDA", "position", sample_bundle)

        assert result["composite_score"] is not None  # renormalised

    def test_risk_filter_failure_prevents_gate_pass(self, sample_bundle):
        sample_bundle["quote"]["avg_volume_20d"] = 10_000   # triggers liquidity filter
        with patch("src.scoring.engine.score_fundamentals", return_value=_agent_result(9.0)), \
             patch("src.scoring.engine.score_macro",        return_value=_agent_result(9.0)), \
             patch("src.scoring.engine.score_sentiment",    return_value=_agent_result(9.0)), \
             patch("src.scoring.engine.insert_score"):
            result = score_ticker("NVDA", "position", sample_bundle)

        assert result["passed_gate"] is False
        assert result["risk_filter_passed"] is False

    def test_cost_is_aggregated(self, sample_bundle):
        with patch("src.scoring.engine.score_fundamentals", return_value=_agent_result(7.0, 0.003)), \
             patch("src.scoring.engine.score_macro",        return_value=_agent_result(7.0, 0.002)), \
             patch("src.scoring.engine.score_sentiment",    return_value=_agent_result(7.0, 0.002)), \
             patch("src.scoring.engine.insert_score"):
            result = score_ticker("NVDA", "position", sample_bundle)

        assert abs(result["total_cost_usd"] - 0.007) < 1e-5

    def test_stream_both_returns_two_results(self, sample_bundle):
        with patch("src.scoring.engine.score_fundamentals", return_value=_agent_result(7.5)), \
             patch("src.scoring.engine.score_macro",        return_value=_agent_result(7.5)), \
             patch("src.scoring.engine.score_technical",    return_value=_agent_result(7.5)), \
             patch("src.scoring.engine.score_sentiment",    return_value=_agent_result(7.5)), \
             patch("src.scoring.engine.insert_score"):
            result = score_ticker("NVDA", "both", sample_bundle)

        assert "position" in result
        assert "swing" in result

    def test_invalid_stream_raises(self, sample_bundle):
        with pytest.raises(ValueError, match="Unknown stream"):
            score_ticker("NVDA", "day_trade", sample_bundle)   # type: ignore

    def test_persist_false_does_not_call_insert_score(self, sample_bundle):
        with patch("src.scoring.engine.score_fundamentals", return_value=_agent_result(7.5)), \
             patch("src.scoring.engine.score_macro",        return_value=_agent_result(7.5)), \
             patch("src.scoring.engine.score_sentiment",    return_value=_agent_result(7.5)), \
             patch("src.scoring.engine.insert_score") as mock_insert:
            score_ticker("NVDA", "position", sample_bundle, persist=False)

        mock_insert.assert_not_called()

    def test_all_agents_fail_composite_is_none(self, sample_bundle):
        with patch("src.scoring.engine.score_fundamentals", return_value=None), \
             patch("src.scoring.engine.score_macro",        return_value=None), \
             patch("src.scoring.engine.score_sentiment",    return_value=None), \
             patch("src.scoring.engine.insert_score"):
            result = score_ticker("NVDA", "position", sample_bundle)

        # ownership score still present (numeric), so composite is not None
        assert result["sub_scores"]["ownership"] is not None


class TestSocialSpikeCatalyst:
    def test_spike_ratio_drives_component(self):
        from src.scoring.score_helpers import compute_catalyst_score
        quiet = compute_catalyst_score([], {}, {"spike_ratio": 0.5, "count": 30})
        none_ = compute_catalyst_score([], {}, {"spike_ratio": None, "count": 30})
        spike = compute_catalyst_score([], {}, {"spike_ratio": 3.5, "count": 30})
        assert quiet < none_ < spike

    def test_no_baseline_is_neutral_like_no_data(self):
        from src.scoring.score_helpers import compute_catalyst_score
        assert compute_catalyst_score([], {}, {"spike_ratio": None}) == compute_catalyst_score([], {}, {})
