# Investing System

**An LLM stock-screening pipeline that measures whether its own signals work.**

Claude agents score a watchlist from structured market data. A deterministic engine applies
weights, risk filters and exit rules, and a dashboard tracks the positions you take. It never
places trades. What sets it apart is the evaluation layer: a leakage-controlled backtest
against a random-entry null, deterministic evals for grounding and consistency, and per-call
observability for cost, latency and failures.

## Results

<!-- RESULTS:START -->
**Backtest: swing technical signal, out-of-sample 2026-07-01 → 2026-11-16** (200 decisions, 10 tickers, gate 6.5, LLM `claude-haiku-5-5`). Over the same window: SPY -0.53%, equal-weight universe +1.23%.

| Signal | Trades | Hit rate | Mean trade | Random-entry mean | p vs random | IC (score↔return) |
|---|---|---|---|---|---|---|
| Same rubric as plain code | 97 | 47.4% | -0.41% | -0.23% | 0.6603 | -0.0164 |
| LLM technical agent | 33 | 57.6% | +0.56% | -0.25% | 0.1838 | 0.0073 |

In-sample check (2024-01-02 → 2026-07-01, rules only, 677 trades): mean trade +0.37% vs random +0.51%, p = 0.8272, IC -0.0516.

LLM vs rubric-as-code: rank correlation 0.9409, same pass/fail decision on 68% of 200 decisions.

**Better, or just stricter?** With the rules gate raised to 7.5 to match the LLM's selectivity, the plain-code rubric takes 39 trades for a mean of +0.50% (p = 0.1748), about the same as the LLM. The LLM's apparent edge comes from a stricter threshold, not better judgment.

LLM scoring cost: $0.0451 for 200 decisions via the Batch API (0 failures); reruns are served from the local cache for $0.

![Equity](outputs/backtests/20261117_202118_claude-haiku-5-5/equity.png)

![Calibration](outputs/backtests/20261117_202118_claude-haiku-5-5/calibration.png)

Full report: [`outputs/backtests/20261117_202118_claude-haiku-5-5/report.md`](outputs/backtests/20261117_202118_claude-haiku-5-5/report.md)

**Backtest: position stream (fundamentals), 35 large caps, returns vs SPY.** Point-in-time annual reports, decisions every 10 trading days, live exit rules.

| Period | Signal | Strategy | Trades | Mean excess vs SPY | Random picks | p vs random | Per-date IC (t) |
|---|---|---|---|---|---|---|---|
| In-sample (2023-01 → 2026-09, 87 dates) | Rubric as plain code | gate ≥ 7.0 | 713 | -1.77% | -0.58% | 1.0 | -0.0329 (-1.45) |
| In-sample (2023-01 → 2026-09, 87 dates) | Rubric as plain code | top-5 per date | 430 | -2.01% | -0.60% | 0.997 | |
| Out-of-sample (2026-07 → 2026-11, 10 dates) | Rubric as plain code | gate ≥ 7.0 | 86 | -0.63% | +0.77% | 0.9121 | -0.0226 (-0.53) |
| Out-of-sample (2026-07 → 2026-11, 10 dates) | Rubric as plain code | top-5 per date | 50 | -0.36% | +0.75% | 0.7752 | |
| Out-of-sample (2026-07 → 2026-11, 10 dates) | LLM fundamentals agent | gate ≥ 7.0 | 52 | -2.10% | +0.77% | 0.989 | -0.0207 (-0.36) |
| Out-of-sample (2026-07 → 2026-11, 10 dates) | LLM fundamentals agent | top-5 per date | 50 | -2.48% | +0.75% | 0.991 | |

![Position calibration](outputs/backtests/position_20261117_210418_claude-haiku-5-5/calibration.png)

Full report: [`outputs/backtests/position_20261117_210418_claude-haiku-5-5/report.md`](outputs/backtests/position_20261117_210418_claude-haiku-5-5/report.md)

**Evals: technical agent on 40 frozen real-data items** (consistency: 10 items × 5 runs)

| Model | Valid JSON | Grounded rationale | Rubric MAE | Score std on repeat | Gate flips on repeat | $ per 1k calls | p50 latency |
|---|---|---|---|---|---|---|---|
| `claude-haiku-5-5` | 100% | 100% | 0.8927 | 0.246 | 10% | $0.42 | 4.0s |

<!-- RESULTS:END -->

**What this shows:** the evaluation layer caught three things that a demo would have hidden.
The swing rubric has no edge. The LLM's swing "improvement" was just a stricter threshold. And
the fundamentals rubric picked *worse* than random against SPY from 2023 to 2026, because it
favoured cheap-looking stocks over the compounders that kept rallying. The LLM didn't fix that
out of sample, though that test is effectively about five bets, and the report says so. See
[`docs/WRITEUP.md`](docs/WRITEUP.md), including the bug I found in my own eval grader.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        P[Prices<br/>yfinance] & F[Fundamentals<br/>FMP] & N[News<br/>Nimble / NewsAPI] & R[Social<br/>Stocktwits] & E[Insiders<br/>SEC EDGAR] & O[Options flow]
    end
    Ingest --> B[Per-ticker<br/>data bundle]
    B --> A1[Fundamentals agent] & A2[Technical agent] & A3[Sentiment agent] & A4[Macro agent]
    A1 & A2 & A3 & A4 --> S[Scoring engine<br/>weights · risk filters · gate]
    S -->|passes gate| RA[Research agent<br/>tool use · cited memo]
    S --> D[(SQLite)]
    D --> X[Exit checker<br/>stops · trailing · time · thesis decay]
    D --> UI[Streamlit dashboard<br/>+ Excel report]
    C{{base.py: every Claude call<br/>telemetry · pricing · caching<br/>structured outputs · refusal handling}} -.-> A1 & A2 & A3 & A4 & RA
    BT[Backtest harness] -.->|point-in-time,<br/>anonymised| A2
    EV[Eval suite] -.->|frozen dataset| A2
```

| Component | What it does | Where |
|---|---|---|
| Scoring agents | One structured Claude call each, strict JSON schema, validated, skip-and-log on failure | `src/agents/*_agent.py` |
| Scoring engine | Weighted composite per stream, weight renormalisation on agent failure, risk filters, gate | `src/scoring/` |
| Exit tracking | Stop loss, targets, trailing stop, time stop, earnings buffer, LLM thesis-decay re-scoring | `src/exits/` |
| **Backtest** | Point-in-time features, next-open fills, conservative intrabar rules, LLM vs rules vs random | `src/backtest/` |
| **Evals** | Frozen real-data eval set; grounding, rubric agreement, consistency, cost, latency per model | `src/evals/` |
| **Research agent** | Tool-using agent: step budget, evidence ids, citation validation, mock data withheld, traces | `src/agents/research_agent.py` |
| **Observability** | Every Claude call recorded with tokens, cost, latency, status, request id | `llm_calls` table, dashboard |
| **MCP server** | The whole system as tools for Claude Desktop / Claude Code, with spend caps | `mcp_server.py` |

### Design decisions worth asking about

- **Why are the scorers single calls and not agents?** Each one answers a fixed question from
  fixed inputs. A single structured call is cheaper, faster, deterministic to test, and easy to
  batch. Research is the one place where the next step depends on what the last step found, so
  it is the one place that uses a tool loop.
- **Look-ahead leakage, two kinds.** *Data* leakage: features are computed from history
  truncated at the decision date, and entries fill at the next day's open. *Model* leakage: an
  LLM may remember how a stock traded. Backtest inputs are anonymised (no ticker, no date,
  prices rebased to 100), and LLM results are reported only after `BACKTEST_OOS_START`.
- **Random-entry null, not just "did it make money."** In a rising market almost any long
  strategy makes money. The test is whether the signal's trades beat the same number of random
  trades drawn from the same pool with the same exits.
- **Rules ablation.** The technical rubric is also implemented as plain code (`src/backtest/rules.py`).
  If the LLM can't beat its own rubric applied mechanically, it is adding cost, not signal.
- **No LLM-as-judge in evals.** Every grader is code, so the evals are cheap, reproducible and
  can't hallucinate themselves.
- **Mock data never reaches a model in research.** The collectors fall back to synthetic data
  for demos. The research agent's tools withhold it and report a data gap instead.
- **SQLite, on purpose.** This is a single-user, single-writer app, and SQLite in WAL mode is
  the right tool. All SQL lives in one module (`src/utils/database.py`), so a move to Postgres
  would be contained if it were ever needed.
- **Cost controls.** Batch API for backtests (50% off), a local response cache (reruns are
  free and reproducible), prompt caching on the shared system prompt, a pre-run estimate, and a
  hard `--max-cost` cap.

---

## Quick start

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add ANTHROPIC_API_KEY (required); others optional
python init_db.py
```

| Command | What it does | Cost |
|---|---|---|
| `python run.py --yes` | Ingest → score → exit-check → Excel report | ~5 Claude calls / ticker |
| `streamlit run dashboard.py` | Dashboard (plays, positions, backtest, evals, observability, research traces) | free |
| `python backtest.py` | Swing backtest, rules baseline only | free |
| `python backtest.py --stream position` | Position backtest (point-in-time FMP fundamentals, vs SPY) | free (~105 FMP calls first run) |
| `python backtest.py --llm batch --model claude-haiku-5-5` | + LLM agent via Batch API | asks first, capped |
| `python evals.py run --models claude-haiku-5-5` | Eval suite on the frozen dataset | asks first, capped |
| `python research.py NVDA` | Cited research memo with a full trace | ~$0.002 (Haiku) |
| `python mcp_server.py` | MCP server (see below) | read tools free |
| `pytest tests -q` | 349 tests, no API key or network needed for the new phases | free |

API keys: **`ANTHROPIC_API_KEY`** is required. FMP, NewsAPI/Nimble and Unusual Whales are
optional. Social sentiment comes from Stocktwits' public stream (no key). Without them those sources fall back to deterministic mock data (flagged as
such, and never shown to the research agent).

### Use it from Claude (MCP server)

`mcp_server.py` exposes the system as an [MCP](https://modelcontextprotocol.io) server, so you can
ask Claude Desktop or Claude Code about your plays in plain English. Claude calls the tools,
including the backtest that argues *against* acting on a play.

| Tools | Cost |
|---|---|
| `get_new_plays` · `get_open_positions` · `get_exit_log` · `get_performance` | free (DB) |
| `get_backtest_summary` · `get_eval_results` · `get_llm_spend` · `list_research_runs` · `get_research_trace` | free (DB / artifacts) |
| `get_ticker_snapshot`: live technicals + Stocktwits sentiment | free (network) |
| `run_research`: cited memo from the research agent | ~$0.002 on Haiku |
| `score_ticker`: live scoring, ~5 Claude calls | off unless `MCP_ALLOW_SCORING=1` |

Paid tools share a per-session cap (`MCP_MAX_SPEND_USD`, default $1). Tools are annotated
read-only or paid, stdout is kept protocol-clean, and nothing can place trades or edit
positions. A `demo_walkthrough` prompt gives a guided tour.

**Claude Code:**
```bash
claude mcp add investing-system -- "$PWD/venv/bin/python" "$PWD/mcp_server.py"
```

**Claude Desktop:** add to `~/Library/Application Support/Claude/claude_desktop_config.json`
under `mcpServers`, then restart Claude Desktop:
```json
"investing-system": {
  "command": "/absolute/path/to/investing_system/venv/bin/python",
  "args": ["/absolute/path/to/investing_system/mcp_server.py"]
}
```

### Deploy

```bash
docker compose up -d --build     # dashboard on :8501 + weekday scheduler (16:45 ET)
READ_ONLY=1 docker compose up -d # public demo: hides forms and run buttons
```

CI (`.github/workflows/ci.yml`) runs the test suite and builds the image on every push.

---

## Limitations (read before trusting any number here)

- **Only the technical sub-score is backtested.** News, social sentiment and options flow can't be
  reconstructed as of past dates for free, so the full swing composite and the position
  stream are not validated.
- **The out-of-sample window is short** (months, not years), and the universe is ten large,
  correlated tech names. Decisions on the same date are correlated, so the p-values are optimistic.
- **Daily bars only.** Intrabar ordering is unknown. The simulator assumes the stop is hit
  before the target, adds 5 bps of slippage per side, and doesn't model the earnings buffer.
- **Anonymisation reduces memorisation risk but doesn't remove it**, since indicator
  patterns could still be recognisable.
- Not investment advice. The system does not trade.

## Project structure

```
config/settings.py           all keys, weights, thresholds, model pricing, budgets
src/agents/                  base.py (client layer), batch.py, 5 scoring agents, research_agent.py
src/data/                    collectors + ingestion (compute_technicals shared with the backtest)
src/scoring/  src/exits/     scoring engine, risk filters, exit rules, performance attribution
src/backtest/                data, features (leakage controls), rules, simulator, metrics, runner, report
src/evals/                   checks (graders), dataset (frozen sets), runner
src/reporting/               Excel report, dashboard tab renderers
evals/datasets/              frozen eval sets (checked in)
outputs/backtests|evals/     curated result runs (checked in), others gitignored
tests/test_phase1-9.py       one file per phase
```
