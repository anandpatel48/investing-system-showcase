"""
src/agents/base.py
──────────────────
Shared Claude API call helper used by every agent.

Responsibilities
  - Client creation (lazy singleton)
  - Building request params (shared by live calls and the Batch API)
  - Prompt caching on the stable system prompt
  - Optional structured outputs (JSON schema enforced server-side)
  - Refusal / max_tokens handling — never silently returns a partial answer
  - Per-model cost accounting, including cache and batch pricing
  - A local response cache so backtest / eval reruns are free and reproducible
  - Telemetry: every request is recorded in the llm_calls table

All agents receive structured JSON and return validated JSON.
"""

import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import anthropic
from config import settings
from config.settings import (
    ANTHROPIC_API_KEY,
    BATCH_DISCOUNT,
    CLAUDE_EFFORT,
    CLAUDE_MAX_TOKENS,
    CLAUDE_MODEL,
    MODEL_PRICING,
)

logger = logging.getLogger(__name__)

_client: anthropic.Anthropic | None = None

# Models that accept the server-side refusal fallback parameter
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Flipped off for the rest of the process if the API rejects the parameter
_fallback_supported = True


class ClaudeCallError(RuntimeError):
    """Raised when a request completes but its output must not be used."""

    def __init__(self, status: str, message: str):
        super().__init__(f"{status}: {message}")
        self.status = status


def _get_client() -> anthropic.Anthropic:
    """Lazy singleton — avoids creating a client when the key is absent (tests)."""
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY or None)
    return _client


# ── Pricing ────────────────────────────────────────────────────────────────

def compute_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    batch: bool = False,
) -> float:
    """
    Return the USD cost of one request.

    Cache writes bill at 1.25x the input rate and cache reads at the model's
    cache-read rate. Batch requests bill at BATCH_DISCOUNT of standard.
    Unknown models are priced at the default model's rates.
    """
    p_in, p_out, p_cache = MODEL_PRICING.get(
        model, MODEL_PRICING.get(CLAUDE_MODEL, (4.0, 20.0, 0.2))
    )
    cost = (
        input_tokens * p_in
        + output_tokens * p_out
        + cache_read_tokens * p_cache
        + cache_write_tokens * p_in * 1.25
    ) / 1_000_000
    if batch:
        cost *= BATCH_DISCOUNT
    return round(cost, 6)


# ── Request construction ───────────────────────────────────────────────────

def build_params(
    prompt: str,
    system: str = "",
    model: Optional[str] = None,
    effort: Optional[str] = None,
    max_tokens: Optional[int] = None,
    output_schema: Optional[dict] = None,
) -> dict[str, Any]:
    """
    Build Messages API params. Used for both live calls and Batch API requests
    so the two paths send byte-identical prompts (and share the local cache).

    The system prompt carries a cache breakpoint: it is identical across every
    ticker, so once it exceeds the model's minimum cacheable size, repeated calls
    read it from cache at ~10% of the input price. Below that size the API
    silently skips caching at no extra cost.
    """
    params: dict[str, Any] = {
        "model": model or CLAUDE_MODEL,
        "max_tokens": max_tokens or CLAUDE_MAX_TOKENS,
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {"effort": effort or CLAUDE_EFFORT},
    }
    if system:
        params["system"] = [{
            "type": "text",
            "text": system,
            "cache_control": {"type": "ephemeral"},
        }]
    if output_schema:
        params["output_config"]["format"] = {"type": "json_schema", "schema": output_schema}
    return params


def cache_key(params: dict[str, Any]) -> str:
    """Stable hash of a request — identical requests map to the same cache file."""
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()


def _cache_path(key: str) -> Path:
    return Path(settings.LLM_CACHE_DIR) / f"{key}.json"


def read_local_cache(params: dict[str, Any]) -> Optional[dict]:
    """Return a previously stored response for these exact params, or None."""
    path = _cache_path(cache_key(params))
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        logger.warning("[base] unreadable cache entry %s: %s", path.name, exc)
        return None


def write_local_cache(params: dict[str, Any], record: dict) -> None:
    """Persist a successful response so identical future requests are free."""
    try:
        path = _cache_path(cache_key(params))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record))
    except Exception as exc:
        logger.warning("[base] could not write cache entry: %s", exc)


# ── Telemetry ──────────────────────────────────────────────────────────────

def record_call(**fields: Any) -> Optional[int]:
    """Insert an llm_calls row. Telemetry must never break the pipeline."""
    try:
        from src.utils.database import insert_llm_call
        return insert_llm_call(**fields)
    except Exception as exc:
        logger.debug("[base] telemetry write skipped: %s", exc)
        return None


def mark_call_failed(call_id: Optional[int], status: str, message: str = "") -> None:
    """Flag a recorded call whose output failed parsing or validation."""
    if call_id is None:
        return
    try:
        from src.utils.database import update_llm_call_status
        update_llm_call_status(call_id, status, message)
    except Exception as exc:
        logger.debug("[base] telemetry update skipped: %s", exc)


def extract_text(content: list) -> str:
    """
    Join the text blocks of a response. Current models may return thinking
    blocks before the answer, so content[0] is not necessarily text.
    """
    parts = []
    for block in content:
        btype = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
        if btype == "text":
            parts.append(block["text"] if isinstance(block, dict) else block.text)
    return "".join(parts)


# ── Live call ──────────────────────────────────────────────────────────────

def _send(params: dict[str, Any]):
    """Send one request, adding the refusal fallback where supported."""
    global _fallback_supported
    client = _get_client()
    use_fallback = (
        settings.CLAUDE_ENABLE_FALLBACK
        and _fallback_supported
        and params["model"] in _FALLBACK_MODELS
    )
    if not use_fallback:
        return client.messages.create(**params)
    try:
        return client.beta.messages.create(
            **params, betas=[_FALLBACK_BETA], fallbacks="default"
        )
    except anthropic.BadRequestError as exc:
        if "fallback" not in str(exc).lower():
            raise
        logger.warning("[base] refusal fallback rejected by API — disabling (%s)", exc)
        _fallback_supported = False
        return client.messages.create(**params)


def call_claude(
    prompt: str,
    system: str = "",
    *,
    model: Optional[str] = None,
    agent: Optional[str] = None,
    context: str = "live",
    effort: Optional[str] = None,
    max_tokens: Optional[int] = None,
    output_schema: Optional[dict] = None,
    use_cache: bool = False,
) -> dict[str, Any]:
    """
    Send a prompt to Claude and return a dict with keys:
      content, cost_usd, input_tokens, output_tokens, model, latency_ms,
      from_cache, call_id

    use_cache=True serves identical requests from the local response cache
    (cost 0) — used by the backtest and evals so reruns are reproducible.

    Raises anthropic.APIError on transport/API errors and ClaudeCallError on
    refusals or truncated output. Callers must catch.
    """
    params = build_params(prompt, system, model, effort, max_tokens, output_schema)
    model_id = params["model"]

    if use_cache:
        cached = read_local_cache(params)
        if cached is not None:
            call_id = record_call(
                model=model_id, status="ok", agent=agent, context=context,
                input_tokens=cached.get("input_tokens", 0),
                output_tokens=cached.get("output_tokens", 0),
                cost_usd=0.0, latency_ms=0.0, from_local_cache=True,
            )
            return {**cached, "cost_usd": 0.0,
                    "original_cost_usd": cached.get("cost_usd", 0.0),
                    "original_latency_ms": cached.get("latency_ms"),
                    "latency_ms": 0.0, "from_cache": True, "call_id": call_id}

    start = time.perf_counter()
    try:
        response = _send(params)
    except anthropic.BadRequestError as exc:
        if output_schema and "format" in str(exc).lower():
            # Schema rejected by the API — fall back to prompt-only JSON + local validation
            logger.warning("[base] structured output rejected, retrying without: %s", exc)
            params["output_config"].pop("format", None)
            response = _send(params)
        else:
            record_call(model=model_id, status="api_error", agent=agent, context=context,
                        latency_ms=(time.perf_counter() - start) * 1000,
                        error_message=str(exc))
            raise
    except anthropic.APIError as exc:
        record_call(model=model_id, status="api_error", agent=agent, context=context,
                    latency_ms=(time.perf_counter() - start) * 1000, error_message=str(exc))
        raise
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    usage = response.usage
    in_tok = getattr(usage, "input_tokens", 0) or 0
    out_tok = getattr(usage, "output_tokens", 0) or 0
    c_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    c_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    served_by = getattr(response, "model", None) or model_id
    cost = compute_cost(served_by, in_tok, out_tok, c_read, c_write)
    request_id = getattr(response, "_request_id", None)

    stop = getattr(response, "stop_reason", None)
    status = {"refusal": "refusal", "max_tokens": "max_tokens"}.get(stop, "ok")
    call_id = record_call(
        model=served_by, status=status, agent=agent, context=context,
        input_tokens=in_tok, output_tokens=out_tok,
        cache_read_tokens=c_read, cache_write_tokens=c_write,
        cost_usd=cost, latency_ms=latency_ms, request_id=request_id,
    )
    if status != "ok":
        raise ClaudeCallError(status, f"stop_reason={stop} request_id={request_id}")

    record = {
        "content": extract_text(response.content),
        "cost_usd": cost,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "model": served_by,
        "latency_ms": latency_ms,
    }
    if use_cache:
        write_local_cache(params, record)
    return {**record, "original_cost_usd": cost, "original_latency_ms": latency_ms,
            "from_cache": False, "call_id": call_id}


# ── Parsing ────────────────────────────────────────────────────────────────

def parse_json_response(raw: str, agent_name: str, call_id: Optional[int] = None) -> dict | None:
    """
    Extract and parse JSON from a Claude response string.
    Claude sometimes wraps JSON in markdown fences — strips those first.
    Returns None and logs on parse failure (and flags the telemetry row).
    """
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        # drop opening fence (```json or ```) and closing fence
        inner = [l for l in lines[1:] if l.strip() != "```"]
        text = "\n".join(inner).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.error("[%s] JSON parse failed: %s | raw=%r", agent_name, exc, (raw or "")[:200])
        mark_call_failed(call_id, "parse_error", str(exc))
        return None
    if not isinstance(parsed, dict):
        logger.error("[%s] JSON response is not an object: %r", agent_name, text[:200])
        mark_call_failed(call_id, "parse_error", "top-level JSON is not an object")
        return None
    return parsed
