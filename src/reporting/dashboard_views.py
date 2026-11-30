"""
src/reporting/dashboard_views.py
─────────────────────────────────
Streamlit renderers for the Backtest, Evals, Observability and Research tabs.
Kept out of dashboard.py so that file stays a thin layout shell.

Colours follow the backtest charts: LLM blue, rules orange, unfiltered aqua.
"""

import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.settings import SWING_SCORE_GATE

COLORS = {"LLM agent": "#2a78d6", "Rules baseline": "#eb6834", "All candidates": "#1baf7a"}


def _pct(x: Optional[float], digits: int = 2) -> str:
    return "—" if x is None else f"{x * 100:+.{digits}f}%"


# ── Backtest ───────────────────────────────────────────────────────────────

def render_backtest() -> None:
    """Headline numbers, interactive equity curve and calibration for the latest run."""
    from src.backtest.report import load_latest_summary
    st.subheader("Backtest — does the technical signal beat chance?")
    s = load_latest_summary()
    if not s:
        st.info("No backtest yet. Run `python backtest.py` (free, rules only) or "
                "`python backtest.py --llm batch` to include the LLM agent.")
        return
    cfg, oos = s["config"], s.get("out_of_sample") or {}
    st.caption(f"Run {s['generated_at']} · {', '.join(cfg['tickers'])} · gate {cfg['gate']} · "
               f"out-of-sample from {cfg['oos_start']} · model {cfg.get('model') or '—'}")

    rows = []
    for col, sig in (oos.get("signals") or {}).items():
        g = sig["gated"]
        rows.append({
            "Signal": "LLM agent" if col == "llm_score" else "Rules baseline",
            "Trades": g.get("n_trades", 0),
            "Hit rate": f"{(g.get('hit_rate') or 0) * 100:.1f}%",
            "Mean trade": _pct(g.get("mean_return")),
            "Random-entry mean": _pct(sig["random_null"].get("null_mean")),
            "p vs random": sig.get("p_value_vs_random"),
            "IC": sig["ic"].get("ic"),
            "Max DD (10% sizing)": _pct(sig.get("max_drawdown_10pct_sizing"), 1),
        })
    if rows:
        c = st.columns(3)
        c[0].metric(f"{cfg['benchmark']} buy & hold (OOS)", _pct(oos.get("benchmark_buy_hold")))
        c[1].metric("Equal-weight universe (OOS)", _pct(oos.get("universe_equal_weight_buy_hold")))
        c[2].metric("Candidate decisions (OOS)", oos.get("n_decisions", 0))
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    art = Path(s["artifacts_dir"])
    dec_path = art / "decisions.csv"
    if dec_path.exists():
        _equity_chart(pd.read_csv(dec_path), cfg["oos_start"])
    for name, caption in (("calibration.png", "Mean trade return by score bucket"),
                          ("null_distribution.png", "Observed vs. random-entry null distribution")):
        if (art / name).exists():
            st.image(str(art / name), caption=caption)

    llm = s.get("llm_scoring")
    if llm:
        st.caption(f"LLM scoring: {llm['scored']}/{llm['requested']} scored, {llm['failed']} failed, "
                   f"{llm['from_cache']} from cache, ${llm['cost_usd']:.4f} ({llm['mode']}).")
    with st.expander("Full report"):
        md = art / "report.md"
        if md.exists():
            st.markdown(md.read_text().split("![")[0])


def render_position_backtest() -> None:
    """Position-stream (fundamentals) backtest: gate and top-K vs random, excess over SPY."""
    from src.backtest.position_runner import load_latest_position_summary
    st.subheader("Position stream — do fundamentals pick winners? (returns vs SPY)")
    s = load_latest_position_summary()
    if not s:
        st.info("No position backtest yet. Run `python backtest.py --stream position`.")
        return
    cfg = s["config"]
    st.caption(f"Run {s['generated_at']} · {len(cfg['tickers'])} large caps · decisions every "
               f"{cfg['decision_every_bars']} trading days · point-in-time annual fundamentals · "
               f"model {cfg.get('model') or '—'}")
    rows = []
    for key, label in (("out_of_sample", "Out-of-sample"), ("in_sample", "In-sample")):
        p = s.get(key) or {}
        for col, sig in (p.get("signals") or {}).items():
            name = "LLM agent" if col == "llm_score" else "Rules baseline"
            g, tk, ic = sig["gate"], sig["top_k"], sig["cross_sectional_ic"]
            rows.append({"Period": label, "Signal": name, "Strategy": f"gate ≥ {cfg['gate']}",
                         "Trades": g["gated"].get("n_trades", 0), "Mean excess": _pct(g["gated"].get("mean_return")),
                         "Random": _pct(g["random_null"].get("null_mean")), "p vs random": g.get("p_value_vs_random"),
                         "Per-date IC": ic.get("mean_ic")})
            if tk.get("top_k_n_trades"):
                rows.append({"Period": label, "Signal": name, "Strategy": f"top-{tk['k']}",
                             "Trades": tk["top_k_n_trades"], "Mean excess": _pct(tk.get("top_k_mean_return")),
                             "Random": _pct(tk.get("random_null_mean")), "p vs random": tk.get("p_value_vs_random"),
                             "Per-date IC": None})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    art = Path(s["artifacts_dir"])
    cols = st.columns(2)
    for c, name in zip(cols, ("calibration.png", "topk_null.png")):
        if (art / name).exists():
            c.image(str(art / name))
    with st.expander("Full position report"):
        md = art / "report.md"
        if md.exists():
            st.markdown(md.read_text().split("![")[0])


def _equity_chart(decisions: pd.DataFrame, oos_start: str) -> None:
    import plotly.graph_objects as go
    from src.backtest.metrics import equity_curve

    oos = decisions[decisions["decision_date"] >= oos_start]
    if "llm_score" in oos and oos["llm_score"].notna().any():
        oos = oos[oos["llm_score"].notna()]
    series = {"All candidates": oos}
    if "rules_score" in oos:
        series["Rules baseline"] = oos[oos["rules_score"] >= SWING_SCORE_GATE]
    if "llm_score" in oos and oos["llm_score"].notna().any():
        series["LLM agent"] = oos[oos["llm_score"] >= SWING_SCORE_GATE]
    fig = go.Figure()
    for name, trades in series.items():
        eq = equity_curve(trades)
        fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name=name, mode="lines",
                                 line={"color": COLORS[name], "width": 2, "shape": "hv"},
                                 hovertemplate="%{x|%b %d}: %{y:.3f}<extra>" + name + "</extra>"))
    fig.add_hline(y=1.0, line_color="#c3c2b7", line_width=1)
    fig.update_layout(title="Out-of-sample equity, 10% of equity per trade", height=360,
                      hovermode="x unified", margin={"l": 40, "r": 20, "t": 50, "b": 30},
                      legend={"orientation": "h", "y": -0.15}, yaxis_title="Equity (start = 1.0)")
    st.plotly_chart(fig, width="stretch")


# ── Evals ──────────────────────────────────────────────────────────────────

def render_evals() -> None:
    """Model comparison table from the latest eval run."""
    from src.evals.runner import load_latest_results
    st.subheader("Evals — technical agent, model comparison")
    r = load_latest_results()
    if not r:
        st.info("No eval run yet. Run `python evals.py run`.")
        return
    st.caption(f"Run {r['generated_at']} · dataset `{r['dataset']}` ({r['n_items']} real OOS items, "
               f"anonymised) · effort `{r['effort']}` · spent ${r['spent_usd']:.4f}")
    rows = []
    for m in r["models"]:
        rows.append({
            "Model": m["model"],
            "Valid JSON": m["validity_rate"],
            "Grounded rationale": m["grounded_rate"],
            "Rubric MAE": m["rubric_mae"],
            "Gate agrees w/ rules": m["gate_agreement_with_rules"],
            "Score std (repeats)": m["consistency_mean_std"],
            "Gate flips (repeats)": m["consistency_gate_flip_rate"],
            "IC": (m.get("ic_vs_forward_return") or {}).get("ic"),
            "$ / 1k calls": m["cost_per_1k_calls_usd"],
            "p50 latency (ms)": m["latency_p50_ms"],
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="percent")
        for c in ("Valid JSON", "Grounded rationale", "Gate agrees w/ rules", "Gate flips (repeats)")
    })
    bad = [(m["model"], it) for m in r["models"] for it in m["items"] if it.get("ungrounded_numbers")]
    if bad:
        with st.expander(f"Ungrounded numbers ({len(bad)} rationales)"):
            for model, it in bad[:25]:
                st.markdown(f"- `{model}` · {it['id']} cited **{it['ungrounded_numbers']}** — "
                            f"{(it.get('rationale') or '')[:240]}")


# ── Observability ──────────────────────────────────────────────────────────

def render_observability() -> None:
    """Spend, latency, failure rates and cache effectiveness from llm_calls."""
    import plotly.express as px
    from src.utils.database import get_llm_calls
    st.subheader("Observability — every Claude call")
    lookback = st.selectbox("Window", [7, 30, 90], index=1, format_func=lambda d: f"Last {d} days")
    rows = get_llm_calls(lookback_days=lookback)
    if not rows:
        st.info("No Claude calls recorded in this window yet.")
        return
    df = pd.DataFrame([dict(r) for r in rows])
    live = df[df["from_local_cache"] == 0]
    c = st.columns(5)
    c[0].metric("Spend", f"${df['cost_usd'].sum():.2f}")
    c[1].metric("API calls", f"{len(live):,}", help="Excludes local-cache hits")
    c[2].metric("Failure rate", f"{(df['status'] != 'ok').mean() * 100:.1f}%")
    lat = live["latency_ms"].dropna()
    c[3].metric("Latency p50 / p95", f"{lat.median() / 1000:.1f}s / {lat.quantile(.95) / 1000:.1f}s"
                if len(lat) else "—")
    cached = df["cache_read_tokens"].sum()
    c[4].metric("Prompt-cache reads", f"{cached:,} tok",
                help="Input tokens served from Anthropic's prompt cache at ~10% of the input price")

    df["day"] = pd.to_datetime(df["created_at"]).dt.date
    daily = df.groupby(["day", "context"], as_index=False)["cost_usd"].sum()
    fig = px.bar(daily, x="day", y="cost_usd", color="context", height=300,
                 color_discrete_sequence=["#2a78d6", "#eb6834", "#1baf7a", "#eda100"],
                 labels={"cost_usd": "Spend (USD)", "day": ""}, title="Daily spend by context")
    fig.update_layout(margin={"l": 40, "r": 20, "t": 50, "b": 30}, bargap=0.3)
    st.plotly_chart(fig, width="stretch")

    by = (df.groupby(["context", "agent", "model"], dropna=False)
            .agg(calls=("id", "count"), spend_usd=("cost_usd", "sum"),
                 failures=("status", lambda s: int((s != "ok").sum())),
                 p50_latency_ms=("latency_ms", "median"),
                 avg_output_tokens=("output_tokens", "mean"),
                 local_cache_hits=("from_local_cache", "sum"), batched=("batch", "sum"))
            .reset_index().sort_values("spend_usd", ascending=False))
    st.dataframe(by.round(4), hide_index=True, width="stretch")
    fails = df[df["status"] != "ok"]
    if not fails.empty:
        with st.expander(f"Failures ({len(fails)})"):
            st.dataframe(fails[["created_at", "context", "agent", "model", "status", "error_message",
                                "request_id"]], hide_index=True, width="stretch")


# ── Research ───────────────────────────────────────────────────────────────

def render_research(read_only: bool = False) -> None:
    """Run the research agent and browse step-by-step traces of past runs."""
    from src.utils.database import get_agent_traces
    st.subheader("Research agent — cited pre-trade memos")
    if not read_only:
        with st.form("research"):
            t = st.text_input("Ticker").upper()
            go_ = st.form_submit_button("Research")
        if go_ and t:
            from src.agents.research_agent import memo_to_markdown, run_research
            with st.spinner(f"Researching {t}…"):
                st.markdown(memo_to_markdown(run_research(t)))

    rows = get_agent_traces(limit_runs=20)
    if not rows:
        st.info("No research runs yet. Try `python research.py NVDA`.")
        return
    df = pd.DataFrame([dict(r) for r in rows])
    runs = (df.groupby(["run_id", "ticker"], as_index=False).agg(started=("created_at", "min"))
              .sort_values("started", ascending=False))
    labels = {r.run_id: f"{r.ticker} · {r.started} · {r.run_id}" for r in runs.itertuples()}
    run_id = st.selectbox("Trace", list(labels), format_func=labels.get)
    for r in df[df["run_id"] == run_id].itertuples():
        payload = json.loads(r.payload) if r.payload else {}
        title = f"step {r.step} · {r.event_type}" + (f" · `{r.tool_name}`" if r.tool_name else "")
        with st.expander(title, expanded=r.event_type == "memo"):
            st.json(payload)
