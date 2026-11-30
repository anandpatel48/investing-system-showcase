"""
src/backtest/report.py
───────────────────────
Static charts (PNG) and a Markdown report for a backtest run.

Chart colours follow a validated categorical order (blue, orange, aqua —
the first three slots pass colour-vision-deficiency separation in every
pairing). Colour follows the entity: LLM is always blue, rules always
orange, unfiltered baseline always aqua, in every chart.
"""

import json
import sys
from pathlib import Path
from typing import Any, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.backtest.metrics import equity_curve, random_entry_baseline

COLORS = {"llm_score": "#2a78d6", "rules_score": "#eb6834", "all": "#1baf7a"}
LABELS = {"llm_score": "LLM agent", "rules_score": "Rules baseline", "all": "All candidates (no filter)"}
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def _style(ax, title: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)


def render_charts(
    run_dir: Path,
    summary: dict[str, Any],
    decisions: pd.DataFrame,
    benchmark: Optional[pd.DataFrame] = None,
) -> list[Path]:
    """Write equity.png, calibration.png and null_distribution.png for the OOS period."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from config.settings import SWING_SCORE_GATE

    oos_start = summary["config"]["oos_start"]
    oos = decisions[decisions["decision_date"] >= oos_start]
    cols = [c for c in ("llm_score", "rules_score") if c in oos and oos[c].notna().any()]
    if oos.empty or not cols:
        return []
    # Compare signals on the same decisions: restrict to rows the LLM scored, if it ran
    if "llm_score" in cols:
        oos = oos[oos["llm_score"].notna()]
    written: list[Path] = []

    # 1. Equity curves — same 10% sizing for every series
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150, facecolor=SURFACE)
    series = {c: equity_curve(oos[oos[c] >= SWING_SCORE_GATE]) for c in cols}
    series["all"] = equity_curve(oos)
    for key, eq in series.items():
        ax.plot(eq.index, eq.values, color=COLORS[key], linewidth=2, label=LABELS[key], drawstyle="steps-post")
        ax.annotate(f"{(eq.iloc[-1] - 1) * 100:+.1f}%", (eq.index[-1], eq.iloc[-1]),
                    xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK_2, va="center")
    ax.axhline(1.0, color=AXIS, linewidth=1)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    _style(ax, f"Out-of-sample equity, 10% of equity per trade (from {oos_start})", "Equity (start = 1.0)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    p = run_dir / "equity.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    written.append(p)

    # 2. Calibration — small multiples, one panel per signal, shared y axis
    fig, axes = plt.subplots(1, len(cols), figsize=(max(6.5, 4.2 * len(cols)), 3.8), dpi=150,
                             sharey=True, facecolor=SURFACE, squeeze=False)
    for ax, c in zip(axes[0], cols):
        cal = pd.DataFrame(summary["out_of_sample"]["signals"][c]["calibration"])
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
        _style(ax, LABELS[c], "Mean trade return (%)" if c == cols[0] else "")
    fig.suptitle("Calibration: mean trade return by score bucket", x=0.02, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    p = run_dir / "calibration.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    written.append(p)

    # 3. Random-entry null distribution with observed means
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150, facecolor=SURFACE)
    for c in cols:
        gated = oos[oos[c] >= SWING_SCORE_GATE]
        if gated.empty:
            continue
        null = random_entry_baseline(oos["return_pct"], len(gated))
        if not null.get("trials"):
            continue
        ax.hist(null["draws"] * 100, bins=40, color=COLORS[c], alpha=0.35, edgecolor=SURFACE,
                label=f"Random entry, n={len(gated)} (null for {LABELS[c]})")
        obs = gated["return_pct"].mean() * 100
        ax.axvline(obs, color=COLORS[c], linewidth=2)
        ax.annotate(f"{LABELS[c]}: {obs:+.2f}%", (obs, ax.get_ylim()[1] * 0.92), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color=INK_2)
    _style(ax, "Observed mean trade return vs. random entries (same pool, same exits)", "Trials")
    ax.set_xlabel("Mean trade return (%)", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    p = run_dir / "null_distribution.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    written.append(p)
    return written


def _pct(x: Optional[float], digits: int = 2) -> str:
    return "—" if x is None else f"{x * 100:+.{digits}f}%"


def _signal_rows(period: dict[str, Any]) -> list[str]:
    rows = []
    for col, s in (period.get("signals") or {}).items():
        g = s["gated"]
        rows.append(
            f"| {LABELS.get(col, col)} | {g.get('n_trades', 0)} | "
            f"{(g.get('hit_rate') or 0) * 100:.1f}% | {_pct(g.get('mean_return'))} | "
            f"{_pct(s['random_null'].get('null_mean'))} | {s.get('p_value_vs_random') or '—'} | "
            f"{s['ic'].get('ic') if s['ic'].get('ic') is not None else '—'} | "
            f"{g.get('sharpe_annualised_approx') or '—'} | {_pct(s.get('max_drawdown_10pct_sizing'), 1)} |"
        )
    return rows


def render_markdown(summary: dict[str, Any]) -> str:
    """Human-readable report for one run."""
    cfg = summary["config"]
    lines = [
        "# Backtest report",
        "",
        f"Generated {summary['generated_at']} · universe {', '.join(cfg['tickers'])} · "
        f"gate {cfg['gate']} · decisions every {cfg['decision_every_bars']} bars",
        "",
    ]
    header = ("| Signal | Trades | Hit rate | Mean trade | Random-entry mean | p (vs random) | IC | "
              "Sharpe (ann., approx) | Max DD (10% sizing) |\n|---|---|---|---|---|---|---|---|---|")
    for key, title in (("out_of_sample", "Out-of-sample"), ("in_sample", "In-sample (rules only)")):
        p = summary.get(key) or {}
        if not p.get("n_decisions"):
            continue
        lines += [
            f"## {title}: {p['start']} → {p['end']}",
            "",
            f"{p['n_decisions']} candidate decisions. Buy-and-hold over the same window: "
            f"{cfg['benchmark']} {_pct(p.get('benchmark_buy_hold'))}, "
            f"equal-weight universe {_pct(p.get('universe_equal_weight_buy_hold'))}.",
            "",
            header,
            *_signal_rows(p),
            "",
        ]
    llm = summary.get("llm_scoring")
    if llm:
        lines += [
            "## LLM scoring",
            "",
            f"Model `{llm['model']}` · effort `{llm['effort']}` · mode `{llm['mode']}` · "
            f"{llm['scored']}/{llm['requested']} scored · {llm['failed']} failed · "
            f"{llm['skipped_budget']} skipped (budget) · {llm['from_cache']} from local cache · "
            f"cost this run ${llm['cost_usd']:.4f} (original cost of these calls "
            f"${llm.get('original_cost_usd', llm['cost_usd']):.4f})",
            "",
        ]
    agree = summary.get("llm_vs_rules_agreement")
    if agree:
        lines += [
            f"LLM vs rules: Spearman {agree['spearman']}, same gate decision on "
            f"{agree['gate_agreement'] * 100:.1f}% of {agree['n']} decisions.",
            "",
        ]
    ms = summary.get("matched_selectivity")
    if ms:
        r, g = ms["rules"], ms["rules"]["gated"]
        lines += [
            "## Better, or just stricter?",
            "",
            f"The LLM took {ms['llm_trades']} trades. Raising the rules gate to {ms['rules_gate']} so the "
            f"rubric-as-code is equally selective gives {g.get('n_trades')} trades, hit rate "
            f"{(g.get('hit_rate') or 0) * 100:.1f}%, mean trade {_pct(g.get('mean_return'))}, "
            f"p vs random {r.get('p_value_vs_random')}.",
            "",
        ]
    lines += [
        "## How to read this",
        "",
        "- **p (vs random)**: share of 1,000 random draws (same number of trades, same candidate "
        "pool, same exit rules) that did at least as well. Decisions on the same date are "
        "correlated, so treat this as optimistic.",
        "- **IC**: Spearman correlation between score and trade return across *all* candidates.",
        "- Entries at next open; stop beats target on the same bar; 5 bps slippage per side.",
        "- Only the technical sub-score is tested; news/Reddit/options are not point-in-time.",
        "- LLM inputs are anonymised (no ticker, prices rebased to 100) and limited to dates after "
        f"`{cfg['oos_start']}` to reduce training-data leakage.",
        "",
        "![Equity](equity.png)",
        "",
        "![Calibration](calibration.png)",
        "",
        "![Null distribution](null_distribution.png)",
        "",
    ]
    return "\n".join(lines)


def load_latest_summary() -> Optional[dict[str, Any]]:
    """Return the most recent run's summary (used by the dashboard), or None."""
    from config.settings import BACKTEST_RESULTS_DIR
    pointer = Path(BACKTEST_RESULTS_DIR) / "LATEST"
    if not pointer.exists():
        return None
    path = Path(BACKTEST_RESULTS_DIR) / Path(pointer.read_text().strip()).name / "summary.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    data["artifacts_dir"] = str(path.parent)
    return data
