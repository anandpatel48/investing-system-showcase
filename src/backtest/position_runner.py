"""
src/backtest/position_runner.py
────────────────────────────────
Walk-forward backtest of the position stream's fundamentals signal.

  1. Universe of ~50 large caps across sectors; SPY as benchmark.
  2. Every POSITION_DECISION_EVERY trading days (same dates for all names),
     build each name's fundamentals as known that day (filingDate <= date),
     with valuation at that day's price.
  3. Simulate the live position exit rules for every candidate, and measure
     the trade against SPY over the same holding window (excess return), so
     "the market went up" doesn't count as skill.
  4. Score with the rubric-as-code (free) and, out-of-sample, the LLM
     fundamentals agent on anonymised, ratio-only inputs.
  5. Evaluate two ways the live system could use a score:
       gate  — take every name scoring >= POSITION_SCORE_GATE
       top-K — take the K best-scored names on each date
     each against a random null drawn from the same candidates.

Scope note: only the fundamentals component (35% of the live position score)
is tested; macro/sector, institutional ownership and sentiment are not
point-in-time. Holding periods overlap, so p-values are optimistic.
"""

import json
import logging
import math
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.settings import (
    BACKTEST_BENCHMARK,
    BACKTEST_MAX_COST_USD,
    BACKTEST_OOS_START,
    BACKTEST_RANDOM_TRIALS,
    BACKTEST_RESULTS_DIR,
    CLAUDE_EFFORT,
    CLAUDE_MODEL,
    POSITION_BACKTEST_START,
    POSITION_BACKTEST_UNIVERSE,
    POSITION_DECISION_EVERY,
    POSITION_SCORE_GATE,
    POSITION_TOP_K,
)
from src.agents import fundamentals_agent
from src.backtest.data import load_history, load_universe
from src.backtest.fundamentals_data import load_universe_fundamentals, point_in_time_fundamentals
from src.backtest.metrics import empirical_p_value, trade_stats
from src.backtest.position_rules import position_rules_score
from src.backtest.runner import LLMScoringReport, evaluate_signal, score_with_llm
from src.backtest.simulator import simulate_position_trade

logger = logging.getLogger(__name__)

LATEST_POINTER = "LATEST_POSITION"


# ── Decisions ──────────────────────────────────────────────────────────────

def _window_return(bench: pd.DataFrame, entry_date: str, exit_date: str) -> Optional[float]:
    """Benchmark return from the entry day's open to the exit day's close."""
    try:
        o = float(bench.loc[pd.Timestamp(entry_date), "Open"])
        c = float(bench.loc[pd.Timestamp(exit_date), "Close"])
        return c / o - 1
    except KeyError:
        return None


def build_position_decisions(
    histories: dict[str, pd.DataFrame],
    fundamentals: dict[str, dict],
    benchmark: pd.DataFrame,
    start: date,
    end: Optional[date] = None,
    every: int = POSITION_DECISION_EVERY,
) -> pd.DataFrame:
    """
    One row per (decision date, ticker) with point-in-time fundamentals, the
    anonymised agent input, the rules score, the simulated trade, the SPY
    return over the same window and the excess return.
    """
    cal = benchmark.index[(benchmark.index >= pd.Timestamp(start)) &
                          (benchmark.index <= pd.Timestamp(end or date.today()))]
    decision_dates = list(cal[:-1][::every])
    rows: list[dict[str, Any]] = []
    for ticker, hist in histories.items():
        stmts = fundamentals.get(ticker)
        if not stmts:
            continue
        pos = {d: i for i, d in enumerate(hist.index)}
        for d in decision_dates:
            i = pos.get(d)
            if i is None:
                continue
            feats = point_in_time_fundamentals(stmts, d.date(), float(hist["Close"].iloc[i]))
            if feats is None:
                continue
            trade = simulate_position_trade(hist, i)
            if trade is None:
                continue
            spy = _window_return(benchmark, trade.entry_date, trade.exit_date)
            rows.append({
                "ticker": ticker,
                "decision_date": d.date().isoformat(),
                **{f"f_{k}": v for k, v in feats.items()},
                "agent_input": json.dumps({"summary": {**feats, "source": "fmp",
                                                       "basis": "latest annual report filed on or before the decision date"}},
                                          sort_keys=True),
                "rules_score": position_rules_score(feats),
                **trade.to_dict(),
                "spy_return": round(spy, 6) if spy is not None else None,
                "excess_return": round(trade.return_pct - spy, 6) if spy is not None else None,
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.dropna(subset=["excess_return"]).sort_values(["decision_date", "ticker"]).reset_index(drop=True)
    return df


# ── Evaluation ─────────────────────────────────────────────────────────────

def cross_sectional_ic(df: pd.DataFrame, score_col: str, ret_col: str = "excess_return",
                       min_names: int = 5) -> dict[str, Any]:
    """
    Rank correlation of score vs return computed *within each decision date*,
    then averaged — the standard way to ask "on a given day, did higher-scored
    names do better than lower-scored ones?" without market-wide moves.
    """
    ics = []
    for _, g in df[df[score_col].notna()].groupby("decision_date"):
        if len(g) >= min_names and g[score_col].nunique() > 1:
            ics.append(float(g[score_col].rank().corr(g[ret_col].rank())))
    if len(ics) < 2:
        return {"mean_ic": None, "n_dates": len(ics)}
    mean, sd = float(np.mean(ics)), float(np.std(ics, ddof=1))
    return {"mean_ic": round(mean, 4), "t_stat": round(mean / (sd / math.sqrt(len(ics))), 2) if sd else None,
            "share_positive": round(float(np.mean([x > 0 for x in ics])), 3), "n_dates": len(ics)}


def evaluate_top_k(df: pd.DataFrame, score_col: str, k: int = POSITION_TOP_K,
                   ret_col: str = "excess_return", trials: int = BACKTEST_RANDOM_TRIALS,
                   seed: int = 13) -> dict[str, Any]:
    """
    Take the k best-scored names on each date. Null: k random names per date
    from the same candidates, repeated `trials` times.
    """
    pool = df[df[score_col].notna()]
    groups = [g for _, g in pool.groupby("decision_date") if len(g) >= k]
    if not groups:
        return {"n_trades": 0}
    picks = pd.concat([g.sort_values([score_col, "ticker"], ascending=[False, True]).head(k) for g in groups])
    rng = np.random.default_rng(seed)
    arrays = [g[ret_col].to_numpy() for g in groups]
    null = np.array([np.mean(np.concatenate([rng.choice(a, size=k, replace=False) for a in arrays]))
                     for _ in range(trials)])
    stats = trade_stats(picks[ret_col], picks["bars_held"])
    # How many independent bets is this really? Annual fundamentals barely change between
    # dates, so the same names tend to be picked again and again.
    sets = [set(g.sort_values([score_col, "ticker"], ascending=[False, True]).head(k)["ticker"]) for g in groups]
    turnover = [1 - len(a & b) / k for a, b in zip(sets, sets[1:])]
    return {
        "k": k, "n_dates": len(groups), **{f"top_k_{key}": v for key, v in stats.items()},
        "distinct_names_picked": len(set().union(*sets)),
        "avg_turnover_between_dates": round(float(np.mean(turnover)), 3) if turnover else None,
        "random_null_mean": round(float(null.mean()), 5),
        "random_null_p05": round(float(np.percentile(null, 5)), 5),
        "random_null_p95": round(float(np.percentile(null, 95)), 5),
        "p_value_vs_random": empirical_p_value(stats["mean_return"], null),
        "picks_raw_mean_return": round(float(picks["return_pct"].mean()), 5),
        "picks_mean_spy_return": round(float(picks["spy_return"].mean()), 5),
    }


def _period(df: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    if df.empty:
        return {"n_decisions": 0}
    out: dict[str, Any] = {
        "start": df["decision_date"].min(), "end": df["exit_date"].max(),
        "n_decisions": int(len(df)), "n_dates": int(df["decision_date"].nunique()),
        "n_tickers": int(df["ticker"].nunique()),
        "all_candidates_excess": trade_stats(df["excess_return"], df["bars_held"]),
        "all_candidates_raw_mean": round(float(df["return_pct"].mean()), 5),
        "open_at_end_share": round(float(df["exit_reason"].str.contains("end_of_data").mean()), 3),
        "signals": {},
    }
    for c in cols:
        if c in df and df[c].notna().any():
            out["signals"][c] = {
                "gate": evaluate_signal(df, c, gate=POSITION_SCORE_GATE, ret_col="excess_return"),
                "top_k": evaluate_top_k(df, c),
                "cross_sectional_ic": cross_sectional_ic(df, c),
            }
    return out


# ── Orchestration ──────────────────────────────────────────────────────────

def estimate_position_llm_cost(n_calls: int, model: str, batch: bool) -> float:
    """Upper-end estimate: ~1.9k input tokens (cached system prompt counted in full) + ~1.2k output."""
    from config.settings import BATCH_DISCOUNT, MODEL_PRICING
    p_in, p_out, _ = MODEL_PRICING.get(model, (4.0, 20.0, 0.2))
    return round(n_calls * (1900 * p_in + 1200 * p_out) / 1e6 * (BATCH_DISCOUNT if batch else 1.0), 2)


def run_position_backtest(
    tickers: Optional[list[str]] = None,
    llm_mode: str = "none",
    model: str = CLAUDE_MODEL,
    effort: str = CLAUDE_EFFORT,
    max_cost_usd: float = BACKTEST_MAX_COST_USD,
    start: str = POSITION_BACKTEST_START,
    oos_start: str = BACKTEST_OOS_START,
    end: Optional[str] = None,
    output_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run the position-stream backtest and write artifacts. llm_mode: none | sync | batch."""
    tickers = [t.upper() for t in (tickers or POSITION_BACKTEST_UNIVERSE)]
    end_d = date.fromisoformat(end) if end else date.today()
    load_start = date.fromisoformat(start) - timedelta(days=30)

    fundamentals = load_universe_fundamentals(tickers)
    histories = load_universe(list(fundamentals), load_start, end_d)
    benchmark = load_history(BACKTEST_BENCHMARK, load_start, end_d)
    decisions = build_position_decisions(histories, fundamentals, benchmark, date.fromisoformat(start), end_d)
    if decisions.empty:
        raise RuntimeError("no position decisions generated")

    is_df = decisions[decisions["decision_date"] < oos_start].copy()
    oos = decisions[decisions["decision_date"] >= oos_start].copy()
    report: Optional[LLMScoringReport] = None
    if llm_mode in ("sync", "batch") and not oos.empty:
        oos, report = score_with_llm(oos, model, effort, llm_mode, max_cost_usd, agent=fundamentals_agent)

    summary: dict[str, Any] = {
        "stream": "position",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {"tickers": sorted(histories), "n_tickers_requested": len(tickers),
                   "benchmark": BACKTEST_BENCHMARK, "decision_every_bars": POSITION_DECISION_EVERY,
                   "gate": POSITION_SCORE_GATE, "top_k": POSITION_TOP_K, "start": start,
                   "oos_start": oos_start, "end": end_d.isoformat(), "llm_mode": llm_mode,
                   "model": model if llm_mode != "none" else None,
                   "effort": effort if llm_mode != "none" else None},
        "in_sample": _period(is_df, ["rules_score"]),
        "out_of_sample": _period(oos, ["rules_score", "llm_score"]),
        "llm_scoring": report.__dict__ if report else None,
    }

    if report and report.scored:
        both = oos[oos["llm_score"].notna()]
        summary["llm_vs_rules_agreement"] = {
            "n": int(len(both)),
            "spearman": round(float(both["llm_score"].rank().corr(both["rules_score"].rank())), 4),
            "gate_agreement": round(float(((both["llm_score"] >= POSITION_SCORE_GATE) ==
                                           (both["rules_score"] >= POSITION_SCORE_GATE)).mean()), 4),
        }
        n_llm = int((both["llm_score"] >= POSITION_SCORE_GATE).sum())
        if n_llm:
            thr = float(both["rules_score"].sort_values(ascending=False).iloc[n_llm - 1])
            summary["matched_selectivity"] = {
                "llm_trades": n_llm, "rules_gate": round(thr, 3),
                "rules": evaluate_signal(both, "rules_score", gate=thr, ret_col="excess_return"),
            }

    run_dir = output_dir or Path(BACKTEST_RESULTS_DIR) / (
        "position_" + datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{model}" if llm_mode != "none" else "_rules"))
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([is_df, oos], ignore_index=True).to_csv(run_dir / "decisions.csv", index=False)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    try:
        render_position_charts(run_dir, summary)
    except Exception as exc:
        logger.error("[position] chart rendering failed: %s", exc)
    (run_dir / "report.md").write_text(render_position_markdown(summary))
    (Path(BACKTEST_RESULTS_DIR) / LATEST_POINTER).write_text(run_dir.name)
    summary["artifacts_dir"] = str(run_dir)
    return summary


def load_latest_position_summary() -> Optional[dict[str, Any]]:
    """Most recent position-backtest summary, or None."""
    pointer = Path(BACKTEST_RESULTS_DIR) / LATEST_POINTER
    if not pointer.exists():
        return None
    path = Path(BACKTEST_RESULTS_DIR) / pointer.read_text().strip() / "summary.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    data["artifacts_dir"] = str(path.parent)
    return data


# ── Report ─────────────────────────────────────────────────────────────────

_LABELS = {"llm_score": "LLM fundamentals agent", "rules_score": "Rubric as plain code"}


def _pct(x: Optional[float], d: int = 2) -> str:
    return "—" if x is None else f"{x * 100:+.{d}f}%"


def render_position_markdown(s: dict[str, Any]) -> str:
    """Human-readable report for one position-backtest run."""
    cfg = s["config"]
    lines = ["# Position-stream backtest (fundamentals)", "",
             f"Generated {s['generated_at']} · {len(cfg['tickers'])} tickers · decisions every "
             f"{cfg['decision_every_bars']} trading days · gate {cfg['gate']} · top-{cfg['top_k']} · "
             f"returns are **excess over {cfg['benchmark']}** for the same holding window", ""]
    for key, title in (("out_of_sample", "Out-of-sample"), ("in_sample", "In-sample (rules only)")):
        p = s.get(key) or {}
        if not p.get("n_decisions"):
            continue
        allc = p["all_candidates_excess"]
        lines += [f"## {title}: {p['start']} → {p['end']}", "",
                  f"{p['n_decisions']} candidates on {p['n_dates']} dates. Average candidate: "
                  f"{_pct(allc.get('mean_return'))} vs {cfg['benchmark']} "
                  f"(raw {_pct(p['all_candidates_raw_mean'])}). "
                  f"{p['open_at_end_share'] * 100:.0f}% of trades were still open at the end of the data "
                  f"(marked to the last close).", "",
                  "| Signal | Strategy | Trades | Hit rate (vs SPY) | Mean excess | Random mean | p vs random | Per-date IC (t) |",
                  "|---|---|---|---|---|---|---|---|"]
        notes: list[str] = []
        for col, sig in p["signals"].items():
            g, gs, tk, ic = sig["gate"], sig["gate"]["gated"], sig["top_k"], sig["cross_sectional_ic"]
            ic_s = "—" if ic.get("mean_ic") is None else f"{ic['mean_ic']} ({ic.get('t_stat')})"
            lines.append(f"| {_LABELS.get(col, col)} | gate ≥ {cfg['gate']} | {gs.get('n_trades', 0)} | "
                         f"{(gs.get('hit_rate') or 0) * 100:.1f}% | {_pct(gs.get('mean_return'))} | "
                         f"{_pct(g['random_null'].get('null_mean'))} | {g.get('p_value_vs_random')} | {ic_s} |")
            if tk.get("top_k_n_trades"):
                notes.append(f"{_LABELS.get(col, col)} top-{tk['k']}: {tk.get('distinct_names_picked')} distinct names "
                             f"across {tk['n_dates']} dates, {(tk.get('avg_turnover_between_dates') or 0) * 100:.0f}% "
                             f"average turnover between dates.")
                lines.append(f"| {_LABELS.get(col, col)} | top-{tk['k']} per date | {tk['top_k_n_trades']} | "
                             f"{(tk.get('top_k_hit_rate') or 0) * 100:.1f}% | {_pct(tk.get('top_k_mean_return'))} | "
                             f"{_pct(tk.get('random_null_mean'))} | {tk.get('p_value_vs_random')} | |")
        lines += ["", *[f"- {n}" for n in notes], ""] if notes else [""]
    llm = s.get("llm_scoring")
    if llm:
        lines += ["## LLM scoring", "",
                  f"Model `{llm['model']}` · effort `{llm['effort']}` · {llm['mode']} · "
                  f"{llm['scored']}/{llm['requested']} scored · {llm['failed']} failed · "
                  f"original cost ${llm.get('original_cost_usd', llm['cost_usd']):.4f}", ""]
    a = s.get("llm_vs_rules_agreement")
    if a:
        lines += [f"LLM vs rubric-as-code: Spearman {a['spearman']}, same gate decision on "
                  f"{a['gate_agreement'] * 100:.1f}% of {a['n']} decisions.", ""]
    ms = s.get("matched_selectivity")
    if ms:
        g = ms["rules"]["gated"]
        lines += ["## Better, or just stricter?", "",
                  f"The LLM passed {ms['llm_trades']} candidates. Raising the rules gate to {ms['rules_gate']} "
                  f"to match gives {g.get('n_trades')} trades, mean excess {_pct(g.get('mean_return'))}, "
                  f"p vs random {ms['rules'].get('p_value_vs_random')}.", ""]
    lines += ["## How to read this", "",
              f"- **Excess return**: trade return minus {cfg['benchmark']}'s return over the same entry→exit window.",
              "- **Per-date IC**: on each decision date, rank correlation of score vs excess return across names; "
              "averaged over dates (t-stat in brackets). Positive = higher scores did better that day.",
              "- Fundamentals are from the latest *annual* report filed on or before each date (free FMP tier: "
              "5 fiscal years). Valuation uses that day's price. Inputs to the LLM are ratios only — no ticker, "
              "date or dollar amounts.",
              "- Live exit rules: 12% stop, sell ⅓ at +20% and ⅓ at +40%, rest at 75 days. Holding periods "
              "overlap across dates, so p-values are optimistic.",
              "- Only the fundamentals component is tested; macro, ownership and sentiment are not point-in-time.",
              "", "![Calibration](calibration.png)", "", "![Top-K vs random](topk_null.png)", ""]
    return "\n".join(lines)


def render_position_charts(run_dir: Path, s: dict[str, Any]) -> list[Path]:
    """calibration.png (excess return by score bucket) and topk_null.png for the richest period."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.backtest.report import AXIS, COLORS, INK, INK_2, MUTED, SURFACE, _style

    period_key = "out_of_sample" if (s.get("llm_scoring") or {}).get("scored") else "in_sample"
    p = s.get(period_key) or {}
    sigs = p.get("signals") or {}
    if not sigs:
        return []
    written = []
    cols = list(sigs)
    fig, axes = plt.subplots(1, len(cols), figsize=(max(6.5, 4.2 * len(cols)), 3.8), dpi=150,
                             sharey=True, facecolor=SURFACE, squeeze=False)
    for ax, c in zip(axes[0], cols):
        cal = pd.DataFrame(sigs[c]["gate"]["calibration"])
        if cal.empty:
            continue
        x = range(len(cal))
        ax.bar(x, cal["mean_return"] * 100, color=COLORS[c], width=0.6, edgecolor=SURFACE, linewidth=2)
        for xi, (m, n) in enumerate(zip(cal["mean_return"], cal["n"])):
            ax.annotate(f"n={n}", (xi, 0), xytext=(0, -12 if m >= 0 else 4), textcoords="offset points",
                        ha="center", fontsize=7, color=MUTED)
        ax.set_xticks(list(x))
        ax.set_xticklabels(cal["bucket"], rotation=30, fontsize=7)
        ax.axhline(0, color=AXIS, linewidth=1)
        _style(ax, _LABELS[c], "Mean excess return vs SPY (%)" if c == cols[0] else "")
    title = "Out-of-sample" if period_key == "out_of_sample" else "In-sample"
    fig.suptitle(f"{title}: excess return by score bucket", x=0.02, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(run_dir / "calibration.png", facecolor=SURFACE)
    plt.close(fig)
    written.append(run_dir / "calibration.png")

    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150, facecolor=SURFACE)
    for i, c in enumerate(cols):
        tk = sigs[c]["top_k"]
        if not tk.get("top_k_n_trades"):
            continue
        lo, hi, mid = tk["random_null_p05"] * 100, tk["random_null_p95"] * 100, tk["random_null_mean"] * 100
        obs = tk["top_k_mean_return"] * 100
        ax.plot([lo, hi], [i, i], color=MUTED, linewidth=6, solid_capstyle="round", alpha=0.45)
        ax.plot([mid], [i], marker="|", markersize=14, color=INK_2)
        ax.plot([obs], [i], marker="o", markersize=9, color=COLORS[c])
        ax.annotate(f"{obs:+.2f}%  (p={tk['p_value_vs_random']})", (obs, i), xytext=(8, 6),
                    textcoords="offset points", fontsize=8, color=INK_2)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels([f"{_LABELS[c]}, top-{s['config']['top_k']}" for c in cols], fontsize=8, color=INK_2)
    ax.axvline(0, color=AXIS, linewidth=1)
    _style(ax, f"{title}: top-{s['config']['top_k']} picks vs random picks (grey: 5–95% of random)", "")
    ax.set_xlabel("Mean excess return per trade vs SPY (%)", color=INK_2, fontsize=9)
    ax.grid(axis="x", color="#e1e0d9", linewidth=0.8)
    ax.set_ylim(-0.7, len(cols) - 0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "topk_null.png", facecolor=SURFACE)
    plt.close(fig)
    written.append(run_dir / "topk_null.png")
    return written
