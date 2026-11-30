"""
src/backtest/runner.py
───────────────────────
Walk-forward backtest of the swing stream's technical signal.

Pipeline
  1. Load adjusted daily OHLCV for the universe + benchmark.
  2. Every BACKTEST_DECISION_EVERY trading days, per ticker, build the exact
     technical bundle the live system would have seen after that day's close.
  3. Simulate the trade every decision would produce (next-open entry, live
     exit rules) — computed for *all* decisions, so the random-entry null and
     the IC use the full candidate pool.
  4. Score every decision with the deterministic rubric (free).
  5. Score out-of-sample decisions with the LLM technical agent on
     anonymised inputs (sync with local cache, or the Batch API at 50% off),
     under a hard dollar budget.
  6. Compare: LLM vs rules vs random entry vs buy-and-hold.

Scope note: only the technical sub-score is backtested. News, Reddit and
options flow cannot be reconstructed point-in-time for free, so the live
swing composite (which also weights those) is not what is being tested.
"""

import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.settings import (
    BACKTEST_BENCHMARK,
    BACKTEST_DECISION_EVERY,
    BACKTEST_IS_START,
    BACKTEST_LOOKBACK_DAYS,
    BACKTEST_MAX_COST_USD,
    BACKTEST_OOS_START,
    BACKTEST_RANDOM_TRIALS,
    BACKTEST_RESULTS_DIR,
    CLAUDE_EFFORT,
    CLAUDE_MODEL,
    MODEL_PRICING,
    BATCH_DISCOUNT,
    SWING_SCORE_GATE,
    WATCHLIST,
)
from src.agents import technical_agent
from src.agents.base import build_params
from src.backtest.data import load_history, load_universe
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
from src.backtest.rules import rules_score
from src.backtest.simulator import simulate_swing_trade

logger = logging.getLogger(__name__)

MIN_ROWS_FOR_DECISION = 200   # 200 EMA must be defined


# ── 1-4: decisions, outcomes, rules scores ─────────────────────────────────

def build_decisions(
    histories: dict[str, pd.DataFrame],
    start: date,
    end: Optional[date] = None,
    every: int = BACKTEST_DECISION_EVERY,
) -> pd.DataFrame:
    """
    Return one row per (ticker, decision date) with point-in-time technicals,
    the anonymised agent input, the rules score and the simulated trade.
    """
    rows: list[dict[str, Any]] = []
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else None
    for ticker, hist in histories.items():
        eligible = [
            i for i in range(MIN_ROWS_FOR_DECISION - 1, len(hist) - 1)
            if hist.index[i] >= start_ts and (end_ts is None or hist.index[i] <= end_ts)
        ]
        for i in eligible[::every]:
            tech = point_in_time_technicals(hist, i)
            trade = simulate_swing_trade(hist, i)
            if trade is None:
                continue
            rows.append({
                "ticker": ticker,
                "decision_date": hist.index[i].date().isoformat(),
                **{f"t_{k}": v for k, v in tech.items()},
                "agent_input": json.dumps(anonymise(tech), sort_keys=True),
                "rules_score": rules_score(tech),
                **trade.to_dict(),
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["decision_date", "ticker"]).reset_index(drop=True)
    return df


# ── 5: LLM scoring ─────────────────────────────────────────────────────────

# Rough per-call token profile used only for the pre-run estimate; the real
# figures are measured and reported after the run.
_EST_INPUT_TOKENS = 1100
_EST_OUTPUT_TOKENS = {"low": 600, "medium": 1200, "high": 2500, "xhigh": 4000, "max": 6000}


def estimate_llm_cost(n_calls: int, model: str, effort: str, batch: bool) -> float:
    """Upper-end dollar estimate for scoring n_calls decisions."""
    p_in, p_out, _ = MODEL_PRICING.get(model, (4.0, 20.0, 0.2))
    per_call = (_EST_INPUT_TOKENS * p_in + _EST_OUTPUT_TOKENS.get(effort, 1500) * p_out) / 1e6
    return round(n_calls * per_call * (BATCH_DISCOUNT if batch else 1.0), 2)


@dataclass
class LLMScoringReport:
    """What the LLM scoring step did — reported verbatim in the results."""
    model: str
    effort: str
    mode: str
    requested: int = 0
    scored: int = 0
    failed: int = 0
    skipped_budget: int = 0
    from_cache: int = 0
    cost_usd: float = 0.0
    original_cost_usd: float = 0.0   # what the calls cost when first made (cache hits included)
    failures: list[str] = field(default_factory=list)


def score_with_llm(
    df: pd.DataFrame,
    model: str = CLAUDE_MODEL,
    effort: str = CLAUDE_EFFORT,
    mode: str = "sync",
    max_cost_usd: float = BACKTEST_MAX_COST_USD,
    agent: Any = None,
) -> tuple[pd.DataFrame, LLMScoringReport]:
    """
    Add llm_score / llm_breakdown / llm_rationale columns to `df`, scoring each
    row's anonymised `agent_input` with `agent` (default: the technical agent).
    The agent module must expose AGENT_NAME, JSON_SCHEMA, build_request,
    parse_output and score.

    mode='sync'  — live calls with the local cache; stops at max_cost_usd.
    mode='batch' — one Batch API job (50% off); refuses to submit if the
                   estimate exceeds max_cost_usd.
    """
    agent = agent or technical_agent
    report = LLMScoringReport(model=model, effort=effort, mode=mode, requested=len(df))
    out = df.copy()
    out["llm_score"] = np.nan
    out["llm_breakdown"] = None
    out["llm_rationale"] = None
    out["llm_setup_type"] = None

    def _apply(idx: int, parsed: Optional[dict], err: str = "") -> None:
        if parsed is None or parsed.get("score") is None:
            report.failed += 1
            if err and len(report.failures) < 20:
                report.failures.append(err)
            return
        out.at[idx, "llm_score"] = float(parsed["score"])
        out.at[idx, "llm_breakdown"] = json.dumps(parsed.get("breakdown"))
        out.at[idx, "llm_rationale"] = parsed.get("rationale")
        out.at[idx, "llm_setup_type"] = parsed.get("setup_type")
        report.scored += 1

    if mode == "batch":
        from src.agents.batch import run_batch
        estimate = estimate_llm_cost(len(df), model, effort, batch=True)
        if estimate > max_cost_usd:
            raise RuntimeError(f"estimated batch cost ${estimate} exceeds budget ${max_cost_usd}")
        reqs = {}
        for idx, row in df.iterrows():
            prompt, system = agent.build_request(ANON_TICKER, json.loads(row["agent_input"]))
            reqs[f"d{idx:06d}"] = build_params(prompt, system, model, effort,
                                               output_schema=agent.JSON_SCHEMA)
        results = run_batch(reqs, agent=agent.AGENT_NAME, context="backtest")
        for cid, rec in results.items():
            idx = int(cid[1:])
            report.cost_usd += rec.get("cost_usd", 0.0) or 0.0
            report.original_cost_usd += rec.get("original_cost_usd", rec.get("cost_usd", 0.0)) or 0.0
            report.from_cache += int(bool(rec.get("from_cache")))
            if "content" not in rec:
                _apply(idx, None, f"{rec.get('status')}: {rec.get('error')}")
                continue
            _apply(idx, agent.parse_output(rec["content"], ANON_TICKER, rec.get("call_id")),
                   "parse/validation failure")
    else:
        for idx, row in df.iterrows():
            if report.cost_usd >= max_cost_usd:
                report.skipped_budget += 1
                continue
            parsed = agent.score(
                ANON_TICKER, json.loads(row["agent_input"]),
                model=model, context="backtest", effort=effort, use_cache=True,
            )
            if parsed is not None:
                report.cost_usd += parsed.get("cost_usd", 0.0) or 0.0
                report.original_cost_usd += parsed.get("original_cost_usd", parsed.get("cost_usd", 0.0)) or 0.0
                report.from_cache += int(bool(parsed.get("from_cache")))
            _apply(idx, parsed, "api/parse/validation failure (see logs)")
        if report.skipped_budget:
            logger.warning("[backtest] budget reached — %d decisions not scored", report.skipped_budget)

    report.cost_usd = round(report.cost_usd, 4)
    report.original_cost_usd = round(report.original_cost_usd, 4)
    return out, report


# ── 6: strategy evaluation ─────────────────────────────────────────────────

def buy_and_hold_return(hist: pd.DataFrame, start: str, end: str) -> Optional[float]:
    """Close-to-close return of holding from the first bar >= start to the last bar <= end."""
    window = hist[(hist.index >= pd.Timestamp(start)) & (hist.index <= pd.Timestamp(end))]
    if len(window) < 2:
        return None
    return round(float(window["Close"].iloc[-1] / window["Close"].iloc[0] - 1), 5)


def evaluate_signal(
    df: pd.DataFrame,
    score_col: str,
    gate: float = SWING_SCORE_GATE,
    trials: int = BACKTEST_RANDOM_TRIALS,
    ret_col: str = "return_pct",
) -> dict[str, Any]:
    """
    Evaluate one score column on the rows where it is defined: gated-trade
    stats, random-entry null, IC over all candidates, calibration, drawdown.
    `ret_col` selects raw (return_pct) or benchmark-relative (excess_return) returns.
    """
    pool = df[df[score_col].notna()]
    gated = pool[pool[score_col] >= gate]
    stats = trade_stats(gated[ret_col], gated["bars_held"])
    null = random_entry_baseline(pool[ret_col], len(gated), trials=trials)
    eq = equity_curve(gated.assign(return_pct=gated[ret_col]))
    return {
        "score_col": score_col,
        "gate": gate,
        "candidates": int(len(pool)),
        "gated": stats,
        "return_column": ret_col,
        "all_candidates": trade_stats(pool[ret_col], pool["bars_held"]),
        "random_null": {k: v for k, v in null.items() if k != "draws"},
        "p_value_vs_random": (
            empirical_p_value(stats["mean_return"], null.get("draws"))
            if stats.get("n_trades") and null.get("trials") else None
        ),
        "ic": information_coefficient(pool[score_col], pool[ret_col]),
        "calibration": calibration_table(pool[score_col], pool[ret_col]).to_dict("records"),
        "max_drawdown_10pct_sizing": max_drawdown(eq),
        "final_equity_10pct_sizing": round(float(eq.iloc[-1]), 4),
        "exit_reasons": gated["exit_reason"].value_counts().to_dict(),
    }


def _period_summary(
    df: pd.DataFrame,
    score_cols: list[str],
    histories: dict[str, pd.DataFrame],
    benchmark: Optional[pd.DataFrame],
) -> dict[str, Any]:
    if df.empty:
        return {"n_decisions": 0}
    start, end = df["decision_date"].min(), df["exit_date"].max()
    bh = [buy_and_hold_return(h, start, end) for t, h in histories.items() if t in set(df["ticker"])]
    bh = [x for x in bh if x is not None]
    return {
        "start": start,
        "end": end,
        "n_decisions": int(len(df)),
        "tickers": sorted(df["ticker"].unique().tolist()),
        "benchmark_buy_hold": buy_and_hold_return(benchmark, start, end) if benchmark is not None else None,
        "universe_equal_weight_buy_hold": round(float(np.mean(bh)), 5) if bh else None,
        "signals": {c: evaluate_signal(df, c) for c in score_cols if c in df and df[c].notna().any()},
    }


# ── Orchestration ──────────────────────────────────────────────────────────

def run_backtest(
    tickers: Optional[list[str]] = None,
    llm_mode: str = "none",
    model: str = CLAUDE_MODEL,
    effort: str = CLAUDE_EFFORT,
    max_cost_usd: float = BACKTEST_MAX_COST_USD,
    is_start: str = BACKTEST_IS_START,
    oos_start: str = BACKTEST_OOS_START,
    end: Optional[str] = None,
    output_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Run the full backtest and write artifacts. Returns the summary dict.

    llm_mode: 'none' (rules only, free) | 'sync' | 'batch'
    """
    tickers = [t.upper() for t in (tickers or WATCHLIST)]
    end_d = date.fromisoformat(end) if end else date.today()
    load_start = date.fromisoformat(is_start) - timedelta(days=int(BACKTEST_LOOKBACK_DAYS * 1.5))

    histories = load_universe(tickers, load_start, end_d)
    if not histories:
        raise RuntimeError("no price history loaded for any ticker")
    try:
        benchmark = load_history(BACKTEST_BENCHMARK, load_start, end_d)
    except Exception as exc:
        logger.warning("[backtest] benchmark unavailable: %s", exc)
        benchmark = None

    decisions = build_decisions(histories, date.fromisoformat(is_start), end_d)
    if decisions.empty:
        raise RuntimeError("no decisions generated — check dates and history length")
    is_mask = decisions["decision_date"] < oos_start
    in_sample, oos = decisions[is_mask].copy(), decisions[~is_mask].copy()

    llm_report: Optional[LLMScoringReport] = None
    if llm_mode in ("sync", "batch") and not oos.empty:
        oos, llm_report = score_with_llm(oos, model, effort, llm_mode, max_cost_usd)

    summary: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "tickers": tickers, "benchmark": BACKTEST_BENCHMARK,
            "decision_every_bars": BACKTEST_DECISION_EVERY, "gate": SWING_SCORE_GATE,
            "in_sample_start": is_start, "oos_start": oos_start, "end": end_d.isoformat(),
            "llm_mode": llm_mode, "model": model if llm_mode != "none" else None,
            "effort": effort if llm_mode != "none" else None,
        },
        "in_sample": _period_summary(in_sample, ["rules_score"], histories, benchmark),
        "out_of_sample": _period_summary(oos, ["rules_score", "llm_score"], histories, benchmark),
        "llm_scoring": llm_report.__dict__ if llm_report else None,
    }

    if llm_report and llm_report.scored:
        both = oos[oos["llm_score"].notna()]
        summary["llm_vs_rules_agreement"] = {
            "n": int(len(both)),
            "spearman": round(float(both["llm_score"].rank().corr(both["rules_score"].rank())), 4)
            if len(both) > 2 else None,
            "gate_agreement": round(float(
                ((both["llm_score"] >= SWING_SCORE_GATE) == (both["rules_score"] >= SWING_SCORE_GATE)).mean()
            ), 4),
        }
        # Ablation: is the LLM better, or just stricter? Raise the rules gate until it takes
        # (at least) as many trades as the LLM did, and evaluate that on the same decisions.
        n_llm = int((both["llm_score"] >= SWING_SCORE_GATE).sum())
        if n_llm:
            thr = float(both["rules_score"].sort_values(ascending=False).iloc[n_llm - 1])
            summary["matched_selectivity"] = {
                "llm_trades": n_llm,
                "rules_gate": round(thr, 3),
                "rules": evaluate_signal(both, "rules_score", gate=thr),
            }

    run_dir = output_dir or (Path(BACKTEST_RESULTS_DIR) / (
        datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{model}" if llm_mode != "none" else "_rules")
    ))
    write_artifacts(run_dir, summary, pd.concat([in_sample, oos], ignore_index=True), benchmark)
    summary["artifacts_dir"] = str(run_dir)
    return summary


def write_artifacts(
    run_dir: Path,
    summary: dict[str, Any],
    decisions: pd.DataFrame,
    benchmark: Optional[pd.DataFrame],
) -> None:
    """Write decisions.csv, summary.json, charts and report.md; update latest pointer."""
    from src.backtest.report import render_charts, render_markdown

    run_dir.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(run_dir / "decisions.csv", index=False)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    try:
        render_charts(run_dir, summary, decisions, benchmark)
    except Exception as exc:
        logger.error("[backtest] chart rendering failed: %s", exc)
    (run_dir / "report.md").write_text(render_markdown(summary))
    # Store just the run folder name so the pointer works on any checkout
    (Path(BACKTEST_RESULTS_DIR) / "LATEST").write_text(run_dir.name)
