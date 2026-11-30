"""
src/agents/batch.py
────────────────────
Message Batches API runner — 50% cheaper than live calls, for work that
doesn't need an immediate answer (backtests, eval sweeps).

Requests already in the local response cache are served from disk and never
submitted. Results are keyed by custom_id (batch results arrive in any order),
priced at the batch rate, recorded in llm_calls, and written to the local cache
so a later live call with identical params is also free.
"""

import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.agents.base import (
    _get_client,
    compute_cost,
    extract_text,
    read_local_cache,
    record_call,
    write_local_cache,
)

logger = logging.getLogger(__name__)

MAX_BATCH_REQUESTS = 100_000


def run_batch(
    requests: dict[str, dict[str, Any]],
    agent: Optional[str] = None,
    context: str = "backtest",
    poll_seconds: float = 30.0,
    timeout_seconds: float = 24 * 3600,
    on_poll: Optional[Callable[[Any], None]] = None,
) -> dict[str, dict[str, Any]]:
    """
    Run `requests` ({custom_id: messages.create params}) through the Batch API.

    Returns {custom_id: record}. Successful records contain content, cost_usd,
    input_tokens, output_tokens, model, from_cache and call_id. Failed ones
    contain status ('errored' | 'canceled' | 'expired' | 'refusal' | 'max_tokens')
    and error. Every custom_id in the input appears in the output.
    """
    results: dict[str, dict[str, Any]] = {}
    pending: dict[str, dict[str, Any]] = {}

    for cid, params in requests.items():
        cached = read_local_cache(params)
        if cached is not None:
            call_id = record_call(model=params["model"], status="ok", agent=agent, context=context,
                                  input_tokens=cached.get("input_tokens", 0),
                                  output_tokens=cached.get("output_tokens", 0),
                                  cost_usd=0.0, from_local_cache=True, batch=True)
            results[cid] = {**cached, "cost_usd": 0.0, "original_cost_usd": cached.get("cost_usd", 0.0),
                            "from_cache": True, "call_id": call_id}
        else:
            pending[cid] = params

    logger.info("[batch] %d cached, %d to submit", len(results), len(pending))
    if not pending:
        return results
    if len(pending) > MAX_BATCH_REQUESTS:
        raise ValueError(f"batch too large: {len(pending)} > {MAX_BATCH_REQUESTS}")

    client = _get_client()
    batch = client.messages.batches.create(
        requests=[{"custom_id": cid, "params": p} for cid, p in pending.items()]
    )
    logger.info("[batch] submitted %s (%d requests)", batch.id, len(pending))

    deadline = time.monotonic() + timeout_seconds
    while batch.processing_status != "ended":
        if time.monotonic() > deadline:
            raise TimeoutError(f"batch {batch.id} still {batch.processing_status} after timeout")
        time.sleep(poll_seconds)
        batch = client.messages.batches.retrieve(batch.id)
        if on_poll:
            on_poll(batch)
        logger.info("[batch] %s: %s %s", batch.id, batch.processing_status, batch.request_counts)

    for item in client.messages.batches.results(batch.id):
        cid = item.custom_id
        params = pending.get(cid)
        if params is None:
            continue
        rtype = item.result.type
        if rtype != "succeeded":
            err = getattr(item.result, "error", None)
            record_call(model=params["model"], status="api_error", agent=agent, context=context,
                        batch=True, error_message=f"{rtype}: {err}")
            results[cid] = {"status": rtype, "error": str(err)}
            continue

        msg = item.result.message
        u = msg.usage
        in_tok, out_tok = u.input_tokens or 0, u.output_tokens or 0
        c_read = getattr(u, "cache_read_input_tokens", 0) or 0
        c_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        cost = compute_cost(msg.model, in_tok, out_tok, c_read, c_write, batch=True)
        status = {"refusal": "refusal", "max_tokens": "max_tokens"}.get(msg.stop_reason, "ok")
        call_id = record_call(model=msg.model, status=status, agent=agent, context=context,
                              input_tokens=in_tok, output_tokens=out_tok,
                              cache_read_tokens=c_read, cache_write_tokens=c_write,
                              cost_usd=cost, batch=True, request_id=batch.id)
        if status != "ok":
            results[cid] = {"status": status, "error": f"stop_reason={msg.stop_reason}", "cost_usd": cost}
            continue

        record = {"content": extract_text(msg.content), "cost_usd": cost,
                  "input_tokens": in_tok, "output_tokens": out_tok, "model": msg.model}
        write_local_cache(params, record)
        results[cid] = {**record, "from_cache": False, "call_id": call_id}

    for cid in pending:
        results.setdefault(cid, {"status": "missing", "error": "no result returned"})
    return results
