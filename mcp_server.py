"""
mcp_server.py
─────────────
Exposes the investing system as an MCP server, so Claude Desktop, Claude Code
or any MCP client can query plays, positions, backtest and eval results,
LLM spend and research traces, and run cited research, in conversation.

Read-only by default. Paid tools are bounded:
  - run_research  uses MCP_RESEARCH_MODEL (Haiku by default, ~$0.002/memo)
  - score_ticker  is disabled unless MCP_ALLOW_SCORING=1
  - both stop once MCP_MAX_SPEND_USD has been spent in this server process
Nothing here places trades or writes positions.

Run (stdio):
    venv/bin/python mcp_server.py

Claude Code:
    claude mcp add investing-system -- /abs/path/venv/bin/python /abs/path/mcp_server.py
"""

import contextlib
import functools
import json
import logging
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import LOGS_DIR


def _configure_logging() -> None:
    """stdout carries the MCP protocol, so logs go to stderr and a file — never stdout."""
    root = logging.getLogger()
    if root.handlers:
        return
    root.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(name)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    err = logging.StreamHandler(sys.stderr)
    err.setLevel(logging.WARNING)
    err.setFormatter(fmt)
    fh = logging.FileHandler(LOGS_DIR / f"mcp_{datetime.utcnow():%Y%m%d}.log", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    root.addHandler(err)
    root.addHandler(fh)
    from src.utils.logger import quiet_http_loggers
    quiet_http_loggers()


_configure_logging()

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from config import settings
from src.utils import database as db

logger = logging.getLogger("mcp_server")

INSTRUCTIONS = """Tools for a personal stock-screening system built on Claude agents.
It scores a watchlist in two streams (position: weeks-months; swing: 2-10 days), tracks
positions the user entered manually, and measures itself with a backtest and evals.
It never places trades and nothing here is investment advice.

Be candid about evidence. The backtest (get_backtest_summary) shows the swing technical
signal is not statistically significant, and the LLM's apparent edge over the rules comes
from a stricter threshold. Mention this when discussing whether to act on a play.
Prefer the free read-only tools; run_research costs a little money per call."""

mcp = FastMCP("investing-system", instructions=INSTRUCTIONS)

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
READ_ONLY_WEB = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=False, openWorldHint=True)
PAID = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=True)

_session_spend = {"usd": 0.0}


def _safe(fn: Callable[..., Any]) -> Callable[..., Any]:
    """
    Keep stdout clean (third-party libraries sometimes print) and turn
    exceptions into a structured error instead of crashing the server.
    """
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with contextlib.redirect_stdout(sys.stderr):
            try:
                db.init_db()
                return fn(*args, **kwargs)
            except Exception as exc:
                logger.exception("[mcp] %s failed", fn.__name__)
                return {"error": f"{type(exc).__name__}: {exc}"}
    return wrapper


def _rows(rows: list) -> list[dict]:
    return [dict(r) for r in rows]


def _trim(text: Optional[str], n: int = 400) -> Optional[str]:
    return text if not text or len(text) <= n else text[:n] + "…"


def _rationale(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    try:
        return _trim(json.loads(raw).get("rationale"), 300)
    except Exception:
        return None


# ── Current state (free) ───────────────────────────────────────────────────

@mcp.tool(annotations=READ_ONLY)
@_safe
def get_new_plays(stream: Literal["position", "swing", "both"] = "both", lookback_days: int = 3) -> dict:
    """Plays that passed the score gate recently, best first, with sub-scores and each agent's rationale."""
    rows = _rows(db.get_recent_passed_scores(None if stream == "both" else stream, lookback_days))
    plays = []
    for r in rows:
        plays.append({
            "ticker": r["ticker"], "stream": r["stream"], "run_date": r["run_date"],
            "composite_score": r["composite_score"],
            "sub_scores": {k: r[k] for k in ("fundamentals_score", "macro_score", "ownership_score",
                                             "technical_score", "volume_options_score", "catalyst_score",
                                             "sentiment_score") if r.get(k) is not None},
            "risk_filter_passed": bool(r["risk_filter_passed"]),
            "rationales": {k: _rationale(r.get(f"{k}_raw"))
                           for k in ("fundamentals", "technical", "sentiment", "macro") if r.get(f"{k}_raw")},
        })
    return {"gates": {"position": settings.POSITION_SCORE_GATE, "swing": settings.SWING_SCORE_GATE},
            "lookback_days": lookback_days, "count": len(plays), "plays": plays}


@mcp.tool(annotations=READ_ONLY)
@_safe
def get_open_positions(stream: Literal["position", "swing", "both"] = "both") -> dict:
    """Positions the user recorded as taken, with entry, stop, targets, entry score and thesis."""
    rows = _rows(db.get_open_positions(None if stream == "both" else stream))
    keep = ("id", "ticker", "stream", "entry_date", "entry_price", "stop_loss", "target_1", "target_2",
            "shares", "entry_score", "high_water_mark", "thesis")
    return {"count": len(rows), "positions": [{k: r.get(k) for k in keep if k in r} for r in rows]}


@mcp.tool(annotations=READ_ONLY)
@_safe
def get_exit_log(lookback_days: int = 14) -> dict:
    """Exit-rule triggers (stop loss, targets, trailing/time stops, thesis decay) in the window."""
    rows = _rows(db.get_recent_exit_log(lookback_days))
    return {"lookback_days": lookback_days, "count": len(rows), "events": rows}


@mcp.tool(annotations=READ_ONLY)
@_safe
def get_performance(lookback_days: int = 90) -> dict:
    """Realised win rate, expectancy and signal attribution on closed positions."""
    from src.exits.performance import get_attribution_report, get_performance_summary
    return {"lookback_days": lookback_days,
            "position": get_performance_summary("position", lookback_days),
            "swing": get_performance_summary("swing", lookback_days),
            "attribution": get_attribution_report(lookback_days=lookback_days)}


# ── Evidence (free) ────────────────────────────────────────────────────────

@mcp.tool(annotations=READ_ONLY)
@_safe
def get_backtest_summary(stream: Literal["swing", "position"] = "swing") -> dict:
    """
    Latest backtest for a stream.
    swing: the technical signal — LLM vs rules-as-code vs random entry, plus the
           'better or just stricter?' ablation.
    position: the fundamentals signal on ~35 large caps with point-in-time annual reports;
           returns are excess over SPY; gate and top-5 strategies vs random picks; per-date IC.
    """
    if stream == "position":
        from src.backtest.position_runner import load_latest_position_summary
        s = load_latest_position_summary()
        if not s:
            return {"available": False, "hint": "Run `python backtest.py --stream position` first."}

        def psig(v: dict) -> dict:
            g = v["gate"]
            return {"gate": {k: g[k] for k in ("gated", "random_null", "p_value_vs_random", "calibration")},
                    "top_k": v["top_k"], "cross_sectional_ic": v["cross_sectional_ic"]}

        def pper(p: dict) -> dict:
            return {k: p.get(k) for k in ("start", "end", "n_decisions", "n_dates", "n_tickers",
                                          "all_candidates_excess", "open_at_end_share")} | \
                   {"signals": {c: psig(v) for c, v in (p.get("signals") or {}).items()}}

        out = {"available": True, "stream": "position", "generated_at": s["generated_at"], "config": s["config"],
               "out_of_sample": pper(s["out_of_sample"]), "in_sample": pper(s["in_sample"]),
               "llm_vs_rules_agreement": s.get("llm_vs_rules_agreement"),
               "llm_scoring": {k: (s.get("llm_scoring") or {}).get(k)
                               for k in ("model", "mode", "scored", "failed", "original_cost_usd")},
               "limitations": [
                   "Only the fundamentals component is tested; free FMP tier = 5 annual reports, 35 symbols.",
                   "Returns are excess over SPY for the same window; holding periods overlap (p-values optimistic).",
                   "Out-of-sample trades still open at the end of the data are marked to the last close.",
                   "LLM inputs are ratios only — no ticker, date or dollar amounts.",
               ]}
        if s.get("matched_selectivity"):
            ms = s["matched_selectivity"]
            out["matched_selectivity"] = {"llm_trades": ms["llm_trades"], "rules_gate": ms["rules_gate"],
                                          "rules_gated": ms["rules"]["gated"],
                                          "p_value_vs_random": ms["rules"]["p_value_vs_random"]}
        return out

    from src.backtest.report import load_latest_summary
    s = load_latest_summary()
    if not s:
        return {"available": False, "hint": "Run `python backtest.py` first."}

    def sig(v: dict) -> dict:
        return {k: v[k] for k in ("gated", "random_null", "p_value_vs_random", "ic", "calibration",
                                  "max_drawdown_10pct_sizing") if k in v}

    def period(p: dict) -> dict:
        return {k: p.get(k) for k in ("start", "end", "n_decisions", "benchmark_buy_hold",
                                      "universe_equal_weight_buy_hold")} | \
               {"signals": {c: sig(v) for c, v in (p.get("signals") or {}).items()}}

    out = {
        "available": True, "generated_at": s["generated_at"], "config": s["config"],
        "out_of_sample": period(s["out_of_sample"]), "in_sample": period(s["in_sample"]),
        "llm_vs_rules_agreement": s.get("llm_vs_rules_agreement"),
        "llm_scoring": {k: (s.get("llm_scoring") or {}).get(k)
                        for k in ("model", "mode", "scored", "failed", "original_cost_usd")},
        "limitations": [
            "Only the technical sub-score is tested (news/social/options are not point-in-time).",
            "Short out-of-sample window; 10 correlated large-cap tech names; p-values optimistic.",
            "Daily bars: stop assumed before target on the same bar; 5 bps slippage per side.",
            "LLM inputs anonymised (no ticker/date, prices rebased) to limit memorisation.",
        ],
    }
    ms = s.get("matched_selectivity")
    if ms:
        out["matched_selectivity"] = {"llm_trades": ms["llm_trades"], "rules_gate": ms["rules_gate"],
                                      "rules_at_matched_gate": sig(ms["rules"])}
    return out


@mcp.tool(annotations=READ_ONLY)
@_safe
def get_eval_results() -> dict:
    """Latest eval of the technical agent: validity, grounding, rubric adherence, consistency, cost, latency per model."""
    from src.evals.runner import load_latest_results
    r = load_latest_results()
    if not r:
        return {"available": False, "hint": "Run `python evals.py run` first."}
    models = []
    for m in r["models"]:
        examples = [{"id": it["id"], "ungrounded_numbers": it["ungrounded_numbers"],
                     "rationale": _trim(it.get("rationale"), 240)}
                    for it in m["items"] if it.get("ungrounded_numbers")][:3]
        models.append({**{k: v for k, v in m.items() if k != "items"}, "ungrounded_examples": examples})
    return {"available": True, **{k: r.get(k) for k in ("generated_at", "dataset", "n_items", "effort",
                                                       "repeats", "n_consistency_items",
                                                       "rules_ic_vs_forward_return", "regraded_at")},
            "models": models}


@mcp.tool(annotations=READ_ONLY)
@_safe
def get_llm_spend(lookback_days: int = 30) -> dict:
    """Observability: Claude spend, call counts, failure rate, latency and prompt-cache use, by context/agent/model."""
    rows = _rows(db.get_llm_calls(lookback_days))
    if not rows:
        return {"lookback_days": lookback_days, "calls": 0}
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["context"], r["agent"], r["model"]), []).append(r)

    def agg(rs: list[dict]) -> dict:
        lat = [r["latency_ms"] for r in rs if r["latency_ms"] and not r["from_local_cache"]]
        return {"calls": len(rs), "spend_usd": round(sum(r["cost_usd"] or 0 for r in rs), 4),
                "failures": sum(r["status"] != "ok" for r in rs),
                "local_cache_hits": sum(bool(r["from_local_cache"]) for r in rs),
                "batched": sum(bool(r["batch"]) for r in rs),
                "p50_latency_ms": round(statistics.median(lat), 1) if lat else None,
                "prompt_cache_read_tokens": sum(r["cache_read_tokens"] or 0 for r in rs)}

    return {"lookback_days": lookback_days, "total": agg(rows),
            "by_group": sorted(({"context": c, "agent": a, "model": m, **agg(rs)}
                                for (c, a, m), rs in groups.items()),
                               key=lambda g: g["spend_usd"], reverse=True),
            "failure_statuses": sorted({r["status"] for r in rows if r["status"] != "ok"})}


@mcp.tool(annotations=READ_ONLY)
@_safe
def list_research_runs(limit: int = 10) -> dict:
    """Recent research-agent runs (run_id, ticker, time, number of steps)."""
    rows = _rows(db.get_agent_traces(limit_runs=limit))
    runs: dict[str, dict] = {}
    for r in rows:
        run = runs.setdefault(r["run_id"], {"run_id": r["run_id"], "ticker": r["ticker"],
                                            "started": r["created_at"], "steps": 0, "has_memo": False})
        run["steps"] += 1
        run["has_memo"] |= r["event_type"] == "memo"
    return {"runs": sorted(runs.values(), key=lambda x: x["started"], reverse=True)}


@mcp.tool(annotations=READ_ONLY)
@_safe
def get_research_trace(run_id: str) -> dict:
    """Step-by-step trace of one research run: each tool call, its evidence id and result, then the memo."""
    rows = _rows(db.get_agent_traces(run_id))
    if not rows:
        return {"error": f"no trace for run_id {run_id}"}
    return {"run_id": run_id, "ticker": rows[0]["ticker"], "steps": [
        {"step": r["step"], "event": r["event_type"], "tool": r["tool_name"],
         "payload": json.loads(r["payload"]) if r["payload"] else None} for r in rows]}


# ── Live data (free, hits the network) ─────────────────────────────────────

@mcp.tool(annotations=READ_ONLY_WEB)
@_safe
def get_ticker_snapshot(ticker: str) -> dict:
    """Live, no-LLM snapshot: current technicals plus Stocktwits sentiment. Free."""
    from src.agents.research_agent import _social, _technicals
    return {"ticker": ticker.upper(), "technicals": _technicals(ticker.upper()),
            "social": _social(ticker.upper())}


# ── Paid (bounded) ─────────────────────────────────────────────────────────

def _budget_left() -> float:
    return round(settings.MCP_MAX_SPEND_USD - _session_spend["usd"], 4)


@mcp.tool(annotations=PAID)
@_safe
def run_research(ticker: str, max_tool_calls: int = 6) -> dict:
    """
    Run the research agent: it gathers evidence with tools and returns a memo where every
    claim cites evidence ids, plus a citation check. Costs ~$0.002 on the default model.
    """
    from src.agents.research_agent import run_research as _run
    if _budget_left() <= 0:
        return {"error": f"MCP spend cap of ${settings.MCP_MAX_SPEND_USD:.2f} reached for this session."}
    res = _run(ticker, model=settings.MCP_RESEARCH_MODEL,
               max_tool_calls=max(1, min(max_tool_calls, settings.RESEARCH_MAX_TOOL_CALLS)))
    _session_spend["usd"] += res.get("cost_usd") or 0.0
    return {k: res[k] for k in ("run_id", "ticker", "model", "status", "error", "memo", "citations",
                                 "tool_calls", "turns", "cost_usd")} | \
           {"evidence_index": {eid: {"tool": ev["tool"], "available": ev.get("available", True)}
                               for eid, ev in res["evidence"].items()},
            "session_spend_usd": round(_session_spend["usd"], 4), "budget_left_usd": _budget_left()}


@mcp.tool(annotations=PAID)
@_safe
def score_ticker(ticker: str) -> dict:
    """
    Score one ticker live in both streams (~5 Claude calls). Disabled unless the server
    was started with MCP_ALLOW_SCORING=1. Results are saved like a normal pipeline run.
    """
    if not settings.MCP_ALLOW_SCORING:
        return {"error": "Live scoring is disabled. Start the server with MCP_ALLOW_SCORING=1 to enable."}
    if _budget_left() <= 0:
        return {"error": f"MCP spend cap of ${settings.MCP_MAX_SPEND_USD:.2f} reached for this session."}
    from src.data.ingestion_pipeline import ingest_ticker
    from src.scoring.engine import score_ticker as _score
    result = _score(ticker.upper(), "both", ingest_ticker(ticker.upper()))
    spent = sum((r.get("total_cost_usd") or 0.0) for r in result.values())
    _session_spend["usd"] += spent
    return {"ticker": ticker.upper(), "session_spend_usd": round(_session_spend["usd"], 4),
            "streams": {s: {"composite_score": r["composite_score"], "passed_gate": r["passed_gate"],
                            "sub_scores": r["sub_scores"], "risk_filter_reason": r["risk_filter_reason"],
                            "errors": r["errors"],
                            "rationales": {a: _trim(o.get("rationale"), 300)
                                           for a, o in (r.get("agent_outputs") or {}).items()}}
                        for s, r in result.items()}}


# ── Prompt ─────────────────────────────────────────────────────────────────

@mcp.prompt()
def demo_walkthrough() -> str:
    """A guided tour of the system for a live demo."""
    return ("Give me a tour of my investing system using its tools. "
            "1) What passed the gate recently, and what are my open positions? "
            "2) Is the swing signal any good? Use the backtest, including the 'better or just stricter' "
            "result, and explain it plainly. "
            "3) How reliable is the model itself? Use the eval results. "
            "4) What has it cost me? Use LLM spend. "
            "5) Pick one ticker, take a free snapshot, then run research on it and walk me through "
            "the cited memo. Be candid about what the evidence does and doesn't support.")


if __name__ == "__main__":
    mcp.run(transport="stdio")
