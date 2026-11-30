"""
tests/test_phase11.py
──────────────────────
Phase 11 — Position-stream backtest (point-in-time fundamentals).

Synthetic statements and prices only: verifies the filing-date rule,
scale-free features, the rubric-as-code, the position exit simulator
(partials, stop, time stop), excess returns vs the benchmark, per-date IC
and the top-K random null.
"""

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest.fundamentals_data import point_in_time_fundamentals, visible_reports
from src.backtest.position_rules import position_rules_breakdown, position_rules_score
from src.backtest.simulator import SLIPPAGE_BPS, simulate_position_trade

COST = 2 * SLIPPAGE_BPS / 10_000


def statements() -> dict:
    """Two fiscal years: FY2023 filed 2024-02-15, FY2024 filed 2025-02-14."""
    def year(d, filed, rev, gp, ni, fcf, debt, eq, net_debt):
        return (
            {"date": d, "filingDate": filed, "revenue": rev, "grossProfit": gp, "operatingIncome": rev * 0.2,
             "netIncome": ni, "weightedAverageShsOutDil": 100.0},
            {"date": d, "totalDebt": debt, "totalStockholdersEquity": eq, "netDebt": net_debt},
            {"date": d, "freeCashFlow": fcf},
        )
    y24 = year("2024-12-31", "2025-02-14", 1200.0, 600.0, 120.0, 100.0, 200.0, 800.0, -50.0)
    y23 = year("2023-12-31", "2024-02-15", 1000.0, 450.0, 90.0, 80.0, 200.0, 700.0, 10.0)
    return {"income": [y24[0], y23[0]], "balance": [y24[1], y23[1]], "cashflow": [y24[2], y23[2]]}


class TestPointInTime:
    def test_report_invisible_before_filing(self):
        s = statements()
        assert len(visible_reports(s, date(2025, 2, 13))) == 1
        assert len(visible_reports(s, date(2025, 2, 14))) == 2

    def test_needs_two_years(self):
        assert point_in_time_fundamentals(statements(), date(2024, 6, 1), price=20.0) is None

    def test_features(self):
        f = point_in_time_fundamentals(statements(), date(2025, 3, 1), price=20.0)   # mcap = 2000
        assert f["revenue_growth_pct"] == pytest.approx(20.0)
        assert f["gross_margin_pct"] == pytest.approx(50.0)
        assert f["gross_margin_change_pp"] == pytest.approx(5.0)
        assert f["fcf_yield_pct"] == pytest.approx(5.0)
        assert f["pe_ratio"] == pytest.approx(2000 / 120, abs=0.1)
        assert f["debt_to_equity"] == pytest.approx(0.25) and f["net_debt_to_revenue"] < 0
        assert f["fiscal_years_visible"] == 2 and 0 < f["months_since_filing"] < 1

    def test_valuation_moves_with_price_not_report(self):
        cheap = point_in_time_fundamentals(statements(), date(2025, 3, 1), price=10.0)
        rich = point_in_time_fundamentals(statements(), date(2025, 3, 1), price=40.0)
        assert cheap["fcf_yield_pct"] == pytest.approx(4 * rich["fcf_yield_pct"])
        assert cheap["revenue_growth_pct"] == rich["revenue_growth_pct"]

    def test_no_dollar_amounts_reach_features(self):
        f = point_in_time_fundamentals(statements(), date(2025, 3, 1), price=20.0)
        assert not any(k in f for k in ("revenue", "netIncome", "freeCashFlow", "marketCap"))

    def test_negative_equity_flagged(self):
        s = statements()
        s["balance"][0]["totalStockholdersEquity"] = -5.0
        f = point_in_time_fundamentals(s, date(2025, 3, 1), price=20.0)
        assert f["negative_equity"] and f["debt_to_equity"] is None and f["roe_pct"] is None


class TestPositionRules:
    def test_quality_growth_scores_high(self):
        f = {"revenue_growth_pct": 25, "gross_margin_change_pp": 2, "fcf_margin_pct": 20,
             "fcf_yield_pct": 6, "debt_to_equity": 0.2}
        assert position_rules_score(f) == pytest.approx(9.5)

    def test_shrinking_levered_scores_low(self):
        f = {"revenue_growth_pct": -5, "gross_margin_change_pp": -3, "fcf_yield_pct": -1, "debt_to_equity": 2.5}
        assert position_rules_score(f) < 2.5

    def test_negative_equity_is_not_treated_as_low_debt(self):
        assert position_rules_breakdown({"negative_equity": True, "debt_to_equity": None})["debt_health"] == 3.0

    def test_empty(self):
        assert position_rules_score({}) is None


def bars(rows, start="2026-01-05"):
    idx = pd.bdate_range(start, periods=len(rows))
    df = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx)
    df["Volume"] = 1e6
    return df


class TestPositionSimulator:
    def test_stop_loss(self):
        h = bars([(100,) * 4, (100, 101, 99, 100), (99, 99, 87, 88)])
        t = simulate_position_trade(h, 0)
        assert t.exit_reason == "stop_loss" and t.return_pct == pytest.approx(-0.12 - COST)

    def test_partials_then_time_stop(self):
        flat = [(100, 101, 99, 100)] * 60
        rally = [(100, 121, 100, 120)]                     # hits +20% → sell 1/3 at 120
        h = bars([(100,) * 4, (100, 101, 99, 100)] + rally + flat)
        t = simulate_position_trade(h, 0, time_stop_days=75)
        assert t.exit_reason == "target_1+time_stop"
        assert t.return_pct == pytest.approx(0.33 * 0.20 + 0.67 * 0.0 - COST, abs=1e-6)

    def test_both_targets_same_bar(self):
        h = bars([(100,) * 4, (100, 101, 99, 100), (100, 145, 100, 140)] + [(140, 141, 139, 140)] * 60)
        t = simulate_position_trade(h, 0)
        assert t.exit_reason.startswith("target_1+target_2")

    def test_target_2_never_before_target_1_bookkeeping(self):
        h = bars([(100,) * 4, (100, 101, 99, 100)] + [(100, 101, 99, 100)] * 60)
        assert "target" not in simulate_position_trade(h, 0).exit_reason

    def test_end_of_data_marks_to_last_close(self):
        h = bars([(100,) * 4, (100, 101, 99, 100), (100, 106, 99, 105)])
        t = simulate_position_trade(h, 0)
        assert t.exit_reason == "end_of_data" and t.return_pct == pytest.approx(0.05 - COST)


class TestPositionEvaluation:
    def _df(self, n_dates=20, n_names=8, signal=True, seed=0):
        rng = np.random.default_rng(seed)
        rows = []
        for d in range(n_dates):
            for j in range(n_names):
                score = rng.uniform(0, 10)
                ret = (score - 5) * 0.01 * signal + rng.normal(0, 0.01)
                rows.append({"decision_date": f"2025-01-{d + 1:02d}", "ticker": f"T{j}", "score": score,
                             "excess_return": ret, "return_pct": ret, "spy_return": 0.0, "bars_held": 50})
        return pd.DataFrame(rows)

    def test_ic_detects_signal(self):
        from src.backtest.position_runner import cross_sectional_ic
        good = cross_sectional_ic(self._df(signal=True), "score")
        none = cross_sectional_ic(self._df(signal=False), "score")
        assert good["mean_ic"] > 0.8 and good["share_positive"] == 1.0
        assert abs(none["mean_ic"]) < 0.25

    def test_top_k_beats_random_only_with_signal(self):
        from src.backtest.position_runner import evaluate_top_k
        assert evaluate_top_k(self._df(signal=True), "score", k=2, trials=300)["p_value_vs_random"] < 0.01
        assert evaluate_top_k(self._df(signal=False), "score", k=2, trials=300)["p_value_vs_random"] > 0.01

    def test_top_k_picks_k_per_date(self):
        from src.backtest.position_runner import evaluate_top_k
        r = evaluate_top_k(self._df(n_dates=5), "score", k=3, trials=50)
        assert r["top_k_n_trades"] == 15 and r["n_dates"] == 5
        assert 3 <= r["distinct_names_picked"] <= 8 and 0 <= r["avg_turnover_between_dates"] <= 1


def test_build_position_decisions_excess_and_anonymised():
    from src.backtest.position_runner import build_position_decisions
    idx = pd.bdate_range("2025-03-03", periods=120)
    def series(drift):
        c = 100 * np.cumprod(np.full(len(idx), 1 + drift))
        return pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": 1e6}, index=idx)
    spy = series(0.0005)
    df = build_position_decisions({"AAA": series(0.002)}, {"AAA": statements()}, spy, date(2025, 3, 3), every=20)
    assert not df.empty
    assert (df["excess_return"] == (df["return_pct"] - df["spy_return"]).round(6)).all()
    assert (df["excess_return"] > 0).all()                         # outpaced the benchmark
    inp = json.loads(df["agent_input"].iloc[0])["summary"]
    assert "AAA" not in df["agent_input"].iloc[0] and inp["source"] == "fmp"
    assert (df["entry_date"] > df["decision_date"]).all()
