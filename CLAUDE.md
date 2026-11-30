# Investing System — Claude Code Context

## What this is
Automated two-stream stock analysis pipeline in Python using the Anthropic API.
Phase 1 is complete. Always check which phase is done before writing new code.

## Two streams
- **Position plays** (weeks–months): fundamentals 35%, macro/sector 25%, institutional ownership 20%, sentiment 20%. Gate >= 7.0. Stop loss 12%. Time stop 75 days.
- **Swing plays** (2–10 days): technical setup 40%, volume + options 25%, catalyst 20%, sentiment 15%. Gate >= 6.5. Stop loss 6%. Time stop 5 trading days.

## Folder structure
- `config/settings.py` — all keys, weights, thresholds. Never hardcode anything elsewhere.
- `src/utils/database.py` — schema + all DB helpers. Never write raw SQL elsewhere.
- `src/data/` — data fetchers (Phase 2)
- `src/agents/` — Claude prompt agents (Phase 3)
- `src/scoring/` — scoring engine (Phase 4)
- `src/exits/` — exit checker (Phase 5)
- `src/reporting/` — local Excel report generation (Phase 6), invoked via `report.py`; dashboard tab renderers
- `src/backtest/` — point-in-time backtest of the technical signal (Phase 7), invoked via `backtest.py`
- `src/evals/` — deterministic eval suite + frozen datasets in `evals/datasets/` (Phase 8), via `evals.py`
- `src/agents/research_agent.py` — tool-using research agent with cited memos (Phase 9), via `research.py`
- `tests/` — one test file per phase, named test_phaseN.py

## Phase status
- [x] Phase 1 — Foundation (database, config, folder structure)
- [x] Phase 2 — Data ingestion (Reddit, price, financials, news, EDGAR, options)
- [x] Phase 3 — Claude agents (fundamentals, technical, sentiment, macro, thesis decay)
- [x] Phase 4 — Scoring engine
- [x] Phase 5 — Exit tracking + performance
- [x] Phase 6 — Delivery + automation (Excel report, run.py, dashboard.py)
- [x] Phase 7 — Backtest harness (point-in-time features, anonymised LLM inputs, random-entry null)
- [x] Phase 8 — Claude client layer (telemetry, local cache, Batch API, structured outputs) + evals
- [x] Phase 9 — Research agent, observability, Docker/CI/scheduler
- [x] Phase 10 — MCP server (mcp_server.py); Stocktwits replaces Reddit for social sentiment
- [x] Phase 11 — Position-stream backtest: point-in-time FMP annual fundamentals, excess vs SPY, gate + top-K vs random

## Coding rules
- Type hints on every function
- Docstrings on every function
- All errors caught and logged — nothing crashes the pipeline silently
- Every agent returns validated JSON against a strict schema — if it fails, skip and log
- Never ask open-ended market questions to Claude — always pass structured data
- Run tests after every phase: `pytest tests/test_phaseN.py -v`
- Every Claude call goes through `src/agents/base.py` (telemetry, pricing, caching) — never call the SDK directly
- Anything that spends API money (backtest/evals with LLM) must show an estimate, ask before running, and respect a hard `--max-cost` cap
- Backtest/eval LLM inputs must be anonymised (`src/backtest/features.anonymise`) and limited to dates after `BACKTEST_OOS_START`
- Always run scripts from the project root, never from inside src/
- mcp_server.py: never write to stdout (it carries the MCP protocol); paid tools must respect MCP_MAX_SPEND_USD

## Anti-hallucination rules for agents
Claude agents receive structured JSON data only. Every prompt ends with:
"Return ONLY valid JSON matching this schema. If any field cannot be determined
from the data provided, set it to null. Do not infer or add commentary outside the JSON."

## Exit rules summary
| | Position | Swing |
|---|---|---|
| Stop loss | 12% below entry | 6% below entry |
| Time stop | 75 days | 5 trading days |
| Trailing stop trigger | — | Up 8% |
| Earnings buffer | — | Exit 2 days before |
| Min score to hold | 5.0 | 5.0 |