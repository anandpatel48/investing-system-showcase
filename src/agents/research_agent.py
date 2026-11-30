"""
src/agents/research_agent.py
─────────────────────────────
Tool-using research agent for plays that cleared the gate.

Why this one is an agent and the scorers are not
  The five scoring agents answer a fixed question from fixed inputs — a single
  structured call is the right tool, and it's cheaper, faster and testable.
  Research is different: which evidence matters depends on what the first
  look turns up (a breakout on high volume calls for news; heavy insider
  selling calls for fundamentals). So here Claude chooses which tools to call.

Guardrails
  - Step budget: at most RESEARCH_MAX_TOOL_CALLS data-tool calls per run.
  - Every tool result is tagged with an evidence id (E1, E2, …). The memo must
    cite evidence ids for every claim; citations are checked in code.
  - Mock data is never shown to the model. If a source has no real data
    configured, the tool says so and the gap must be listed in the memo.
  - Strict tool schemas; the final answer arrives through a submit_memo tool
    with a strict schema, so the output is always machine-checkable.
  - Every step is written to the agent_traces table.
"""

import json
import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.settings import (
    CLAUDE_MODEL,
    RESEARCH_EFFORT,
    RESEARCH_MAX_TOKENS,
    RESEARCH_MAX_TOOL_CALLS,
)
from src.agents.base import _send, compute_cost, record_call

logger = logging.getLogger(__name__)

AGENT_NAME = "research"
_UNAVAILABLE = {"available": False,
                "reason": "No real data source is configured for this (placeholder data withheld)."}

SYSTEM_PROMPT = """You are an equity research analyst preparing a short pre-trade memo on one stock
that a quantitative screen has flagged. Use the tools to gather evidence, then call submit_memo.

Rules:
- Base every claim on tool results. Each tool result has an evidence_id (E1, E2, ...);
  cite the ids that support each key point and risk.
- Use numbers exactly as they appear in tool results.
- If a tool reports data as unavailable, do not guess — list it under data_gaps.
- You have a limited tool budget. Start with the tools most likely to change your view,
  and stop gathering once more evidence would not change the conclusion.
- Finish by calling submit_memo exactly once. Do not write the memo as plain text."""


def _strict(props: dict, required: Optional[list[str]] = None) -> dict:
    return {"type": "object", "properties": props,
            "required": required if required is not None else list(props), "additionalProperties": False}


_CLAIM = _strict({"claim": {"type": "string"},
                  "evidence_ids": {"type": "array", "items": {"type": "string"}}})

TOOLS: list[dict[str, Any]] = [
    {"name": "get_technicals", "strict": True,
     "description": "Current technical indicators: price vs 20/200 EMA, RSI(14), MACD histogram, "
                    "relative volume, and the classified setup type.",
     "input_schema": _strict({})},
    {"name": "get_price_performance", "strict": True,
     "description": "Total return, realised volatility and max drawdown over a trailing window of trading days.",
     "input_schema": _strict({"window_days": {"type": "integer", "enum": [5, 20, 60, 250]}})},
    {"name": "get_fundamentals", "strict": True,
     "description": "Latest reported fundamentals: revenue growth, margins, free cash flow, leverage, valuation.",
     "input_schema": _strict({})},
    {"name": "get_insider_activity", "strict": True,
     "description": "Insider buys and sells from SEC Form 4 filings over the last 90 days.",
     "input_schema": _strict({})},
    {"name": "get_recent_news", "strict": True,
     "description": "Headlines from the last 7 days with source and publish date.",
     "input_schema": _strict({})},
    {"name": "get_social_sentiment", "strict": True,
     "description": "Stocktwits retail sentiment: self-tagged bullish/bearish counts, posting rate vs "
                    "the ticker's baseline, and the most-liked recent messages.",
     "input_schema": _strict({})},
    {"name": "get_system_scores", "strict": True,
     "description": "This system's latest position and swing scores for the ticker, with sub-scores.",
     "input_schema": _strict({})},
    {"name": "submit_memo", "strict": True,
     "description": "Submit the final memo. Call exactly once, after gathering evidence.",
     "input_schema": _strict({
         "stance": {"type": "string", "enum": ["supportive", "neutral", "against"]},
         "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
         "summary": {"type": "string"},
         "key_points": {"type": "array", "items": _CLAIM},
         "risks": {"type": "array", "items": _CLAIM},
         "data_gaps": {"type": "array", "items": {"type": "string"}},
         "invalidation": {"anyOf": [{"type": "string"}, {"type": "null"}]},
     })},
]


# ── Tool implementations ───────────────────────────────────────────────────

def _technicals(ticker: str) -> dict:
    from src.data.ingestion_pipeline import compute_technicals
    from src.backtest.data import load_history
    from datetime import date, timedelta
    try:
        hist = load_history(ticker, date.today() - timedelta(days=500), refresh=True)
    except Exception:
        return _UNAVAILABLE
    return {"available": True, "as_of": hist.index[-1].date().isoformat(), **compute_technicals(hist)}


def _performance(ticker: str, window_days: int) -> dict:
    from src.backtest.data import load_history
    from datetime import date, timedelta
    try:
        hist = load_history(ticker, date.today() - timedelta(days=500))
    except Exception:
        return _UNAVAILABLE
    closes = hist["Close"].tail(window_days + 1)
    rets = closes.pct_change().dropna()
    dd = float((closes / closes.cummax() - 1).min())
    return {
        "available": True, "window_trading_days": window_days,
        "start": closes.index[0].date().isoformat(), "end": closes.index[-1].date().isoformat(),
        "total_return_pct": round(float(closes.iloc[-1] / closes.iloc[0] - 1) * 100, 2),
        "annualised_volatility_pct": round(float(rets.std() * (252 ** 0.5)) * 100, 2),
        "max_drawdown_pct": round(dd * 100, 2),
    }


def _fundamentals(ticker: str) -> dict:
    from src.data.fmp_collector import get_all_fundamentals, summarise_fundamentals
    summary = summarise_fundamentals(get_all_fundamentals(ticker))
    if summary.get("source") == "mock":
        return _UNAVAILABLE
    return {"available": True, "units": "*_pct fields are percentages", **summary}


def _insiders(ticker: str) -> dict:
    from src.data.edgar_collector import get_insider_trades, summarise_insider_activity
    trades = get_insider_trades(ticker)
    if any(t.get("source") == "mock" for t in trades):
        return _UNAVAILABLE
    return {"available": True, "window_days": 90, **summarise_insider_activity(trades),
            "transactions": [{k: t.get(k) for k in ("filing_date", "insider_name", "transaction_type",
                                                     "shares", "price_per_share")} for t in trades[:10]]}


def _news(ticker: str) -> dict:
    from src.data.news_collector import get_news_articles
    arts = [a for a in get_news_articles(ticker, max_articles=8) if not a.get("mock")]
    if not arts:
        return _UNAVAILABLE
    return {"available": True, "articles": [
        {k: a.get(k) for k in ("published_at", "source", "title", "description")} for a in arts]}


def _social(ticker: str) -> dict:
    from src.data.stocktwits_collector import get_stocktwits_messages, summarise_social
    from src.utils.database import get_social_rate_history
    msgs, meta = get_stocktwits_messages(ticker)
    if meta.get("source") != "stocktwits":
        return _UNAVAILABLE
    try:
        history = get_social_rate_history(ticker)
    except Exception:
        history = []
    top = sorted(msgs, key=lambda m: m.get("likes", 0), reverse=True)[:5]
    return {"available": True, **summarise_social(msgs, meta, history),
            "top_messages": [{k: m.get(k) for k in ("created_at", "sentiment", "likes", "body")} for m in top]}


def _scores(ticker: str) -> dict:
    from src.utils.database import get_latest_score
    out: dict[str, Any] = {"available": False}
    for stream in ("position", "swing"):
        row = get_latest_score(ticker, stream)
        if row:
            out["available"] = True
            out[stream] = {k: row[k] for k in row.keys() if k.endswith("_score") or k in ("run_date", "passed_gate")}
    return out if out["available"] else {**_UNAVAILABLE, "reason": "This ticker has not been scored yet."}


def _dispatch(ticker: str) -> dict[str, Callable[..., dict]]:
    return {
        "get_technicals": lambda: _technicals(ticker),
        "get_price_performance": lambda window_days: _performance(ticker, window_days),
        "get_fundamentals": lambda: _fundamentals(ticker),
        "get_insider_activity": lambda: _insiders(ticker),
        "get_recent_news": lambda: _news(ticker),
        "get_social_sentiment": lambda: _social(ticker),
        "get_system_scores": lambda: _scores(ticker),
    }


# ── Memo validation ────────────────────────────────────────────────────────

def validate_citations(memo: dict, evidence: dict[str, dict]) -> dict[str, Any]:
    """
    Check every key point and risk cites at least one real, *available* evidence id.
    Returns {valid, uncited_claims, unknown_ids, cites_unavailable}.
    """
    uncited, unknown, unavailable = [], [], []
    for section in ("key_points", "risks"):
        for c in memo.get(section) or []:
            ids = c.get("evidence_ids") or []
            if not ids:
                uncited.append(c.get("claim"))
            for eid in ids:
                if eid not in evidence:
                    unknown.append(eid)
                elif not evidence[eid].get("available", True):
                    unavailable.append(eid)
    return {"valid": not (uncited or unknown or unavailable),
            "uncited_claims": uncited, "unknown_ids": sorted(set(unknown)),
            "cites_unavailable": sorted(set(unavailable))}


# ── Agent loop ─────────────────────────────────────────────────────────────

def _trace(run_id: str, ticker: str, step: int, event: str, tool: Optional[str] = None,
           payload: Optional[dict] = None) -> None:
    try:
        from src.utils.database import insert_agent_trace
        insert_agent_trace(run_id, ticker, step, event, tool, payload)
    except Exception as exc:
        logger.debug("[research] trace write skipped: %s", exc)


def run_research(
    ticker: str,
    model: Optional[str] = None,
    max_tool_calls: int = RESEARCH_MAX_TOOL_CALLS,
    effort: str = RESEARCH_EFFORT,
    tools_impl: Optional[dict[str, Callable[..., dict]]] = None,
) -> dict[str, Any]:
    """
    Research `ticker` and return:
      run_id, ticker, memo (or None), citations, tool_calls, evidence,
      cost_usd, turns, status ('ok' | 'no_memo' | 'error'), error.

    tools_impl overrides the data tools (used by tests).
    """
    ticker = ticker.upper()
    model = model or CLAUDE_MODEL
    run_id = uuid.uuid4().hex[:12]
    impl = tools_impl or _dispatch(ticker)
    messages: list[dict[str, Any]] = [{
        "role": "user",
        "content": f"Prepare a pre-trade research memo on {ticker}. "
                   f"You may make at most {max_tool_calls} data-tool calls.",
    }]
    evidence: dict[str, dict] = {}
    memo: Optional[dict] = None
    tool_calls, cost, turns, nudged = 0, 0.0, 0, False
    status, error = "no_memo", None
    max_turns = max_tool_calls + 4

    while turns < max_turns:
        turns += 1
        params = {
            "model": model, "max_tokens": RESEARCH_MAX_TOKENS,
            "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            "tools": TOOLS, "messages": messages, "output_config": {"effort": effort},
        }
        start = time.perf_counter()
        try:
            resp = _send(params)
        except Exception as exc:
            record_call(model=model, status="api_error", agent=AGENT_NAME, context="research",
                        latency_ms=(time.perf_counter() - start) * 1000, error_message=str(exc))
            _trace(run_id, ticker, turns, "error", payload={"error": str(exc)})
            status, error = "error", str(exc)
            break
        u = resp.usage
        c_read = getattr(u, "cache_read_input_tokens", 0) or 0
        c_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        turn_cost = compute_cost(resp.model, u.input_tokens, u.output_tokens, c_read, c_write)
        cost += turn_cost
        stop = resp.stop_reason
        record_call(model=resp.model, status={"refusal": "refusal", "max_tokens": "max_tokens"}.get(stop, "ok"),
                    agent=AGENT_NAME, context="research", input_tokens=u.input_tokens,
                    output_tokens=u.output_tokens, cache_read_tokens=c_read, cache_write_tokens=c_write,
                    cost_usd=turn_cost, latency_ms=round((time.perf_counter() - start) * 1000, 1),
                    request_id=getattr(resp, "_request_id", None))
        if stop in ("refusal", "max_tokens"):
            _trace(run_id, ticker, turns, "error", payload={"stop_reason": stop})
            status, error = "error", f"stop_reason={stop}"
            break

        # Append the assistant turn unmodified (thinking blocks must be passed back as-is)
        messages.append({"role": "assistant", "content": resp.content})
        tool_uses = [b for b in resp.content if b.type == "tool_use"]

        if not tool_uses:
            if nudged:
                break
            nudged = True
            messages.append({"role": "user", "content": "Call submit_memo now with your findings."})
            continue

        results: list[dict[str, Any]] = []
        for tu in tool_uses:
            args = tu.input if isinstance(tu.input, dict) else json.loads(tu.input or "{}")
            if tu.name == "submit_memo":
                memo = args
                _trace(run_id, ticker, turns, "memo", "submit_memo", memo)
                results.append({"type": "tool_result", "tool_use_id": tu.id, "content": "Memo received."})
                continue
            if tu.name not in impl:
                results.append({"type": "tool_result", "tool_use_id": tu.id, "is_error": True,
                                "content": f"Unknown tool {tu.name}"})
                continue
            if tool_calls >= max_tool_calls:
                _trace(run_id, ticker, turns, "budget_exhausted", tu.name)
                results.append({"type": "tool_result", "tool_use_id": tu.id, "is_error": True,
                                "content": "Tool budget exhausted. Call submit_memo with what you have."})
                continue
            tool_calls += 1
            eid = f"E{tool_calls}"
            _trace(run_id, ticker, turns, "tool_call", tu.name, {"evidence_id": eid, "args": args})
            try:
                data = impl[tu.name](**args)
            except Exception as exc:
                logger.error("[research] %s failed: %s", tu.name, exc)
                data = {"available": False, "reason": f"tool error: {exc}"}
            evidence[eid] = {"tool": tu.name, "args": args, **data}
            _trace(run_id, ticker, turns, "tool_result", tu.name, {"evidence_id": eid, **data})
            results.append({"type": "tool_result", "tool_use_id": tu.id,
                            "content": json.dumps({"evidence_id": eid, **data}, default=str)})

        if memo is not None:
            status = "ok"
            break
        messages.append({"role": "user", "content": results})

    citations = validate_citations(memo, evidence) if memo else None
    return {
        "run_id": run_id, "ticker": ticker, "model": model, "status": status, "error": error,
        "memo": memo, "citations": citations, "tool_calls": tool_calls, "evidence": evidence,
        "turns": turns, "cost_usd": round(cost, 5),
    }


def memo_to_markdown(result: dict[str, Any]) -> str:
    """Render a research result for the terminal / dashboard."""
    m = result.get("memo")
    head = (f"# {result['ticker']} research memo\n\nrun `{result['run_id']}` · `{result['model']}` · "
            f"{result['tool_calls']} tool calls · {result['turns']} turns · ${result['cost_usd']:.4f}\n")
    if not m:
        return head + f"\n**No memo produced** ({result['status']}: {result.get('error')})\n"
    cite = result.get("citations") or {}
    fmt = lambda cs: "\n".join(f"- {c['claim']} [{', '.join(c['evidence_ids']) or 'uncited'}]" for c in cs) or "- none"
    lines = [
        head,
        f"**Stance:** {m['stance']} · **Confidence:** {m['confidence']} · "
        f"**Citations:** {'all valid' if cite.get('valid') else 'ISSUES — ' + json.dumps({k: v for k, v in cite.items() if k != 'valid' and v})}",
        "", m["summary"], "", "## Key points", fmt(m.get("key_points") or []),
        "", "## Risks", fmt(m.get("risks") or []),
        "", "## Data gaps", "\n".join(f"- {g}" for g in m.get("data_gaps") or []) or "- none",
        "", f"**Invalidation:** {m.get('invalidation') or '—'}", "", "## Evidence",
    ]
    for eid, ev in result["evidence"].items():
        lines.append(f"- **{eid}** `{ev['tool']}` {json.dumps(ev.get('args') or {})} — "
                     f"{'available' if ev.get('available', True) else 'unavailable'}")
    return "\n".join(lines) + "\n"
