"""
tests/test_phase7.py
─────────────────────
Phase 7 — Backtest harness.

No network and no API key: synthetic OHLC bars, LLM calls patched.
Covers the simulator's conservative fill conventions, point-in-time
slicing, anonymisation, the rules baseline, metrics, and the runner's
budget cap / batch path.
"""

import json
import sys
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest.features import ANON_TICKER, anonymise, point_in_time_technicals
from src.backtest.metrics import (
    calibration_table,
    empirical_p_value,
    equity_curve,
    information_coefficient,
    max_drawdown,
    random_entry_baseline,
    trade_stats,
)
from src.backtest.rules import rules_breakdown, rules_score
from src.backtest.simulator import SLIPPAGE_BPS, simulate_swing_trade

COST = 2 * SLIPPAGE_BPS / 10_000


def bars(rows: list[tuple[float, float, float, float]], start: str = "2026-01-05") -> pd.DataFrame:
    """Build an OHLCV frame from (open, high, low, close) tuples."""
    idx = pd.bdate_range(start, periods=len(rows))
    df = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx)
    df["Volume"] = 1_000_000.0
    return df


def trending(n: int = 260, seed: int = 0, drift: float = 0.001) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + drift + rng.normal(0, 0.01, n))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * 1.005
    low = np.minimum(open_, close) * 0.995
    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close},
                      index=pd.bdate_range("2025-01-01", periods=n))
    df["Volume"] = rng.integers(800_000, 1_500_000, n).astype(float)
    return df


# ── Simulator ──────────────────────────────────────────────────────────────

class TestSimulator:
    def test_enters_at_next_open(self):
        h = bars([(10, 10, 10, 10), (100, 101, 99, 100)] + [(100, 101, 99, 100)] * 5)
        t = simulate_swing_trade(h, 0)
        assert t.entry_price == 100 and t.entry_date == h.index[1].date().isoformat()

    def test_no_next_bar_returns_none(self):
        assert simulate_swing_trade(bars([(100, 101, 99, 100)]), 0) is None

    def test_target_hit(self):
        h = bars([(100,) * 4, (100, 101, 99, 100), (101, 113, 100, 112)])
        t = simulate_swing_trade(h, 0)
        assert t.exit_reason == "target" and t.exit_price == pytest.approx(112.0)
        assert t.return_pct == pytest.approx(0.12 - COST)

    def test_stop_hit(self):
        h = bars([(100,) * 4, (100, 101, 99, 100), (99, 99.5, 93, 94)])
        t = simulate_swing_trade(h, 0)
        assert t.exit_reason == "stop_loss" and t.exit_price == pytest.approx(94.0)

    def test_stop_wins_when_bar_touches_both(self):
        h = bars([(100,) * 4, (100, 101, 99, 100), (100, 115, 90, 105)])
        assert simulate_swing_trade(h, 0).exit_reason == "stop_loss"

    def test_gap_down_fills_at_open_not_stop(self):
        h = bars([(100,) * 4, (100, 101, 99, 100), (85, 86, 84, 85)])
        t = simulate_swing_trade(h, 0)
        assert t.exit_price == pytest.approx(85.0)  # worse than the 94 stop

    def test_time_stop_exits_at_close_of_last_bar(self):
        h = bars([(100,) * 4] + [(100, 101, 99, 100.5)] * 8)
        t = simulate_swing_trade(h, 0)
        assert t.exit_reason == "time_stop" and t.bars_held == 5 and t.exit_price == 100.5

    def test_trailing_stop_after_trigger(self):
        # Entry 100, rallies to high 109 (+9% ≥ 8% trigger) → trail at 109*0.96 = 104.64
        h = bars([(100,) * 4, (100, 101, 99, 100), (101, 109, 100.5, 108), (107, 107.5, 104, 104.5)])
        t = simulate_swing_trade(h, 0)
        assert t.exit_reason == "trailing_stop"
        assert t.exit_price == pytest.approx(109 * 0.96)

    def test_trailing_stop_not_ratcheted_by_same_bar(self):
        # The bar that sets the new high must not also trigger the trail on its own low
        # (bar low 104 < 104.64 would trigger a same-bar trail; prior-bar HWM is only 101)
        h = bars([(100,) * 4, (100, 101, 99, 100), (101, 109, 104.0, 108)] + [(108, 108.5, 107, 108)] * 3)
        assert simulate_swing_trade(h, 0).exit_reason == "time_stop"

    def test_end_of_data(self):
        h = bars([(100,) * 4, (100, 101, 99, 100), (100, 101, 99, 101)])
        assert simulate_swing_trade(h, 0).exit_reason == "end_of_data"


# ── Features / leakage ─────────────────────────────────────────────────────

class TestFeatures:
    def test_point_in_time_ignores_future_rows(self):
        h = trending()
        a = point_in_time_technicals(h, 220)
        h2 = h.copy()
        h2.iloc[221:] = h2.iloc[221:] * 3  # mutate the future
        assert point_in_time_technicals(h2, 220) == a

    def test_ema200_none_without_enough_history(self):
        assert point_in_time_technicals(trending(150), 149)["ema200"] is None

    def test_anonymise_rebases_levels_and_keeps_relatives(self):
        t = point_in_time_technicals(trending(), 240)
        a = anonymise(t)
        assert a["price"] == 100.0
        for k in ("price_vs_20ema", "price_vs_200ema", "rsi_14", "rel_volume", "setup_type"):
            assert a[k] == t[k]
        assert a["ema20"] == pytest.approx(t["ema20"] * 100 / t["price"], abs=0.01)

    def test_anonymised_input_has_no_ticker_or_date(self):
        from src.agents.technical_agent import build_request
        prompt, _ = build_request(ANON_TICKER, anonymise(point_in_time_technicals(trending(), 240)))
        assert "2025" not in prompt and "NVDA" not in prompt and ANON_TICKER in prompt


# ── Rules baseline ─────────────────────────────────────────────────────────

class TestRules:
    strong = {"price": 100, "ema20": 97, "ema200": 90, "rsi_14": 58, "macd_histogram": 0.4,
              "rel_volume": 1.8, "setup_type": "breakout"}
    weak = {"price": 100, "ema20": 106, "ema200": 115, "rsi_14": 30, "macd_histogram": -0.5,
            "rel_volume": 0.7, "setup_type": "breakdown"}

    def test_strong_beats_weak(self):
        assert rules_score(self.strong) > 8 > rules_score(self.weak)

    def test_breakdown_capped(self):
        assert rules_score({**self.strong, "setup_type": "breakdown"}) <= 3.0

    def test_breakdown_components_in_range(self):
        assert all(0 <= v <= 10 for v in rules_breakdown(self.strong).values())

    def test_empty_input(self):
        assert rules_score({}) is None


# ── Metrics ────────────────────────────────────────────────────────────────

class TestMetrics:
    def test_trade_stats(self):
        s = trade_stats(pd.Series([0.1, -0.05, 0.02, -0.01]), pd.Series([5, 5, 5, 5]))
        assert s["n_trades"] == 4 and s["hit_rate"] == 0.5
        assert s["profit_factor"] == pytest.approx(0.12 / 0.06, rel=1e-3)

    def test_trade_stats_empty(self):
        assert trade_stats(pd.Series([], dtype=float)) == {"n_trades": 0}

    def test_equity_and_drawdown(self):
        trades = pd.DataFrame({"exit_date": ["2026-01-02", "2026-01-03", "2026-01-04"],
                               "return_pct": [0.1, -0.2, 0.1]})
        eq = equity_curve(trades, fraction=1.0)
        assert eq.iloc[-1] == pytest.approx(1.1 * 0.8 * 1.1)
        assert max_drawdown(eq) == pytest.approx(-0.2)

    def test_equity_compounds_same_day_exits_into_one_point(self):
        trades = pd.DataFrame({"exit_date": ["2026-01-02", "2026-01-02", "2026-01-05"],
                               "return_pct": [0.1, 0.1, -0.1]})
        eq = equity_curve(trades, fraction=1.0)
        assert len(eq) == 3   # start point + 2 distinct dates
        assert eq.iloc[1] == pytest.approx(1.21) and eq.iloc[-1] == pytest.approx(1.089)

    def test_random_baseline_and_p_value(self):
        pool = pd.Series(np.linspace(-0.05, 0.05, 200))
        null = random_entry_baseline(pool, 20, trials=500)
        assert abs(null["null_mean"]) < 0.01
        assert empirical_p_value(0.04, null["draws"]) < 0.01      # far better than chance
        assert empirical_p_value(-0.04, null["draws"]) > 0.99

    def test_ic_perfect_rank(self):
        s = pd.Series(range(30), dtype=float)
        assert information_coefficient(s, s * 0.01)["ic"] == pytest.approx(1.0)

    def test_ic_small_sample_is_none(self):
        assert information_coefficient(pd.Series([1, 2]), pd.Series([1, 2]))["ic"] is None

    def test_calibration_buckets(self):
        cal = calibration_table(pd.Series([3, 3, 9, 9]), pd.Series([-0.01, -0.02, 0.03, 0.01]))
        assert cal["n"].sum() == 4
        assert cal.iloc[0]["mean_return"] < cal.iloc[-1]["mean_return"]


# ── Runner ─────────────────────────────────────────────────────────────────

@pytest.fixture
def decisions():
    from src.backtest.runner import build_decisions
    hist = {"AAA": trending(330, seed=1), "BBB": trending(330, seed=2, drift=-0.0005)}
    return build_decisions(hist, date(2025, 10, 1))


class TestRunner:
    def test_build_decisions_shape(self, decisions):
        assert not decisions.empty
        assert {"ticker", "decision_date", "agent_input", "rules_score", "return_pct",
                "exit_reason"} <= set(decisions.columns)
        assert (decisions["decision_date"] >= "2025-10-01").all()
        assert (decisions["entry_date"] > decisions["decision_date"]).all()

    def test_agent_input_is_anonymised(self, decisions):
        assert all(json.loads(x)["price"] == 100.0 for x in decisions["agent_input"])

    def test_sync_scoring_respects_budget(self, decisions):
        from src.backtest import runner
        fake = {"score": 7.0, "breakdown": {}, "rationale": "x", "setup_type": None,
                "cost_usd": 0.4, "from_cache": False}
        with patch.object(runner.technical_agent, "score", return_value=dict(fake)) as m:
            out, rep = runner.score_with_llm(decisions.head(10), mode="sync", max_cost_usd=1.0)
        assert m.call_count == 3                     # 0.4 + 0.4 + 0.4 ≥ 1.0 → stop
        assert rep.scored == 3 and rep.skipped_budget == 7
        assert out["llm_score"].notna().sum() == 3

    def test_sync_scoring_counts_failures(self, decisions):
        from src.backtest import runner
        with patch.object(runner.technical_agent, "score", return_value=None):
            out, rep = runner.score_with_llm(decisions.head(4), mode="sync")
        assert rep.failed == 4 and out["llm_score"].isna().all()

    def test_batch_mode_parses_results(self, decisions):
        from src.backtest import runner
        sub = decisions.head(3)
        payload = json.dumps({"score": 8, "breakdown": {}, "rationale": "ok"})

        def fake_batch(reqs, **_):
            ids = list(reqs)
            return {ids[0]: {"content": payload, "cost_usd": 0.01},
                    ids[1]: {"content": "not json", "cost_usd": 0.01},
                    ids[2]: {"status": "errored", "error": "boom"}}

        with patch("src.agents.batch.run_batch", side_effect=fake_batch):
            out, rep = runner.score_with_llm(sub, mode="batch", max_cost_usd=100)
        assert rep.scored == 1 and rep.failed == 2
        assert out["llm_score"].iloc[0] == 8

    def test_batch_mode_refuses_over_budget(self, decisions):
        from src.backtest import runner
        with pytest.raises(RuntimeError, match="exceeds budget"):
            runner.score_with_llm(decisions, mode="batch", max_cost_usd=0.0001)

    def test_evaluate_signal(self, decisions):
        from src.backtest.runner import evaluate_signal
        res = evaluate_signal(decisions, "rules_score", trials=50)
        assert res["candidates"] == len(decisions)
        assert "p_value_vs_random" in res and "calibration" in res

    def test_report_renders(self, decisions, tmp_path):
        from src.backtest.report import render_charts, render_markdown
        from src.backtest.runner import _period_summary
        summary = {
            "generated_at": "now",
            "config": {"tickers": ["AAA", "BBB"], "gate": 6.5, "decision_every_bars": 5,
                       "benchmark": "SPY", "oos_start": "2025-10-01"},
            "in_sample": {"n_decisions": 0},
            "out_of_sample": _period_summary(decisions, ["rules_score"], {}, None),
            "llm_scoring": None,
        }
        md = render_markdown(summary)
        assert "Rules baseline" in md and "Out-of-sample" in md
        assert len(render_charts(tmp_path, summary, decisions)) == 3
