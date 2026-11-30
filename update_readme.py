"""
update_readme.py
────────────────
Regenerate the README's results block from the latest backtest and eval
artifacts, so the numbers in the README can never drift from the data.

Usage:
    python update_readme.py
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import BACKTEST_RESULTS_DIR, BASE_DIR

README = BASE_DIR / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def _pct(x, d: int = 2) -> str:
    return "—" if x is None else f"{x * 100:+.{d}f}%"


def build_block() -> str:
    """Markdown for the README results section."""
    from src.backtest.report import load_latest_summary
    from src.evals.runner import load_latest_results

    out: list[str] = []
    s = load_latest_summary()
    if s:
        cfg, oos = s["config"], s["out_of_sample"]
        rel = Path(s["artifacts_dir"]).relative_to(BASE_DIR)
        out += [
            f"**Backtest: swing technical signal, out-of-sample {oos['start']} → {oos['end']}** "
            f"({oos['n_decisions']} decisions, {len(cfg['tickers'])} tickers, gate {cfg['gate']}, "
            f"LLM `{cfg.get('model') or '—'}`). Over the same window: {cfg['benchmark']} "
            f"{_pct(oos.get('benchmark_buy_hold'))}, equal-weight universe "
            f"{_pct(oos.get('universe_equal_weight_buy_hold'))}.",
            "",
            "| Signal | Trades | Hit rate | Mean trade | Random-entry mean | p vs random | IC (score↔return) |",
            "|---|---|---|---|---|---|---|",
        ]
        names = {"llm_score": "LLM technical agent", "rules_score": "Same rubric as plain code"}
        for col, sig in oos["signals"].items():
            g = sig["gated"]
            out.append(
                f"| {names.get(col, col)} | {g.get('n_trades', 0)} | {(g.get('hit_rate') or 0) * 100:.1f}% | "
                f"{_pct(g.get('mean_return'))} | {_pct(sig['random_null'].get('null_mean'))} | "
                f"{sig.get('p_value_vs_random')} | {sig['ic'].get('ic')} |"
            )
        ins = s.get("in_sample") or {}
        if ins.get("signals", {}).get("rules_score"):
            r = ins["signals"]["rules_score"]
            out += ["", f"In-sample check ({ins['start']} → {ins['end']}, rules only, "
                        f"{r['gated']['n_trades']} trades): mean trade {_pct(r['gated']['mean_return'])} vs "
                        f"random {_pct(r['random_null']['null_mean'])}, p = {r['p_value_vs_random']}, "
                        f"IC {r['ic']['ic']}."]
        agree = s.get("llm_vs_rules_agreement")
        if agree:
            out += ["", f"LLM vs rubric-as-code: rank correlation {agree['spearman']}, same pass/fail "
                        f"decision on {agree['gate_agreement'] * 100:.0f}% of {agree['n']} decisions."]
        ms = s.get("matched_selectivity")
        if ms:
            g = ms["rules"]["gated"]
            out += ["", f"**Better, or just stricter?** With the rules gate raised to {ms['rules_gate']} "
                        f"to match the LLM's selectivity, the plain-code rubric takes {g['n_trades']} trades "
                        f"for a mean of {_pct(g['mean_return'])} (p = {ms['rules']['p_value_vs_random']}), "
                        f"about the same as the LLM. The LLM's apparent edge comes from a stricter "
                        f"threshold, not better judgment."]
        llm = s.get("llm_scoring")
        if llm:
            out += ["", f"LLM scoring cost: ${llm.get('original_cost_usd', llm['cost_usd']):.4f} for "
                        f"{llm['scored']} decisions via the Batch API ({llm['failed']} failures); "
                        f"reruns are served from the local cache for $0."]
        out += ["", f"![Equity]({rel}/equity.png)", "", f"![Calibration]({rel}/calibration.png)", "",
                f"Full report: [`{rel}/report.md`]({rel}/report.md)", ""]

    from src.backtest.position_runner import load_latest_position_summary
    ps = load_latest_position_summary()
    if ps:
        cfg = ps["config"]
        rel = Path(ps["artifacts_dir"]).relative_to(BASE_DIR)
        out += [f"**Backtest: position stream (fundamentals), {len(cfg['tickers'])} large caps, returns "
                f"vs {cfg['benchmark']}.** Point-in-time annual reports, decisions every "
                f"{cfg['decision_every_bars']} trading days, live exit rules.", "",
                "| Period | Signal | Strategy | Trades | Mean excess vs SPY | Random picks | p vs random | Per-date IC (t) |",
                "|---|---|---|---|---|---|---|---|"]
        names = {"llm_score": "LLM fundamentals agent", "rules_score": "Rubric as plain code"}
        for key, label in (("in_sample", "In-sample"), ("out_of_sample", "Out-of-sample")):
            p = ps.get(key) or {}
            if not p.get("n_decisions"):
                continue
            label = f"{label} ({p['start'][:7]} → {p['end'][:7]}, {p['n_dates']} dates)"
            for col, sig in p["signals"].items():
                g, tk, ic = sig["gate"], sig["top_k"], sig["cross_sectional_ic"]
                ic_s = "—" if ic.get("mean_ic") is None else f"{ic['mean_ic']} ({ic.get('t_stat')})"
                out.append(f"| {label} | {names.get(col, col)} | gate ≥ {cfg['gate']} | {g['gated'].get('n_trades', 0)} | "
                           f"{_pct(g['gated'].get('mean_return'))} | {_pct(g['random_null'].get('null_mean'))} | "
                           f"{g.get('p_value_vs_random')} | {ic_s} |")
                if tk.get("top_k_n_trades"):
                    out.append(f"| {label} | {names.get(col, col)} | top-{tk['k']} per date | {tk['top_k_n_trades']} | "
                               f"{_pct(tk.get('top_k_mean_return'))} | {_pct(tk.get('random_null_mean'))} | "
                               f"{tk.get('p_value_vs_random')} | |")
        out += ["", f"![Position calibration]({rel}/calibration.png)", "",
                f"Full report: [`{rel}/report.md`]({rel}/report.md)", ""]

    e = load_latest_results()
    if e:
        out += [
            f"**Evals: technical agent on {e['n_items']} frozen real-data items** "
            f"(consistency: {e['n_consistency_items']} items × {e['repeats']} runs)",
            "",
            "| Model | Valid JSON | Grounded rationale | Rubric MAE | Score std on repeat | Gate flips on repeat | $ per 1k calls | p50 latency |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for m in e["models"]:
            f = lambda v, pct=False: "—" if v is None else (f"{v * 100:.0f}%" if pct else f"{v}")
            out.append(
                f"| `{m['model']}` | {f(m['validity_rate'], True)} | {f(m['grounded_rate'], True)} | "
                f"{f(m['rubric_mae'])} | {f(m['consistency_mean_std'])} | "
                f"{f(m['consistency_gate_flip_rate'], True)} | ${f(m['cost_per_1k_calls_usd'])} | "
                f"{(m['latency_p50_ms'] or 0) / 1000:.1f}s |"
            )
        out.append("")
    return "\n".join(out) if out else "_No results yet — run `python backtest.py` and `python evals.py run`._"


def main() -> None:
    """Replace the block between the RESULTS markers."""
    text = README.read_text()
    block = f"{START}\n{build_block()}\n{END}"
    new = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block, text, flags=re.S)
    README.write_text(new)
    print("README results block updated.")


if __name__ == "__main__":
    main()
