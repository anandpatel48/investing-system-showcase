"""
src/utils/database.py
─────────────────────
SQLite schema + all helper functions.
Every other module reads/writes through these functions — nothing else
touches the database directly.

Tables
──────
  tickers          — master list of tickers being tracked
  positions        — open and closed positions (both streams)
  trades           — individual entry/exit events per position
  scores           — every scoring run with full sub-score breakdown
  signals          — raw signal values before they become scores
  outcomes         — post-close performance record (for attribution)
  exit_log         — every exit trigger event with reason
  weight_history   — monthly snapshots of signal weights
  system_log       — pipeline run log (success / failure / cost)
"""

import sqlite3
import json
import logging
import sys
from datetime import datetime, date
from pathlib import Path
from typing import Optional

# Ensure project root is on sys.path when this file is run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config.settings import DB_PATH

logger = logging.getLogger(__name__)


# ── Connection ─────────────────────────────────────────────────────────────

def get_connection() -> sqlite3.Connection:
    """Return a connection with row_factory set for dict-like access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")   # safer concurrent reads
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# ── Schema ─────────────────────────────────────────────────────────────────

SCHEMA = """

-- ── tickers ────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS tickers (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol          TEXT    NOT NULL UNIQUE,
    company_name    TEXT,
    sector          TEXT,
    market_cap      REAL,
    added_at        TEXT    NOT NULL DEFAULT (datetime('now')),
    is_active       INTEGER NOT NULL DEFAULT 1,   -- 0 = removed from watchlist
    notes           TEXT
);

-- ── positions ──────────────────────────────────────────────────────────────
-- One row per active or closed position.
CREATE TABLE IF NOT EXISTS positions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker              TEXT    NOT NULL,
    stream              TEXT    NOT NULL CHECK(stream IN ('position','swing')),
    status              TEXT    NOT NULL DEFAULT 'open'
                                CHECK(status IN ('open','closed','partial')),

    -- Entry
    entry_date          TEXT    NOT NULL,
    entry_price         REAL    NOT NULL,
    shares              REAL,                       -- optional, for P&L tracking

    -- Targets & stops at entry time
    stop_loss           REAL    NOT NULL,
    target_1            REAL    NOT NULL,
    target_2            REAL,                       -- position plays only
    trailing_stop       REAL,                       -- set once triggered
    high_water_mark     REAL,                       -- for trailing stop calc

    -- Exit
    exit_date           TEXT,
    exit_price          REAL,
    exit_reason         TEXT,                       -- stop/target/time/thesis/manual

    -- Scores at entry
    entry_score         REAL    NOT NULL,
    entry_score_detail  TEXT,                       -- JSON of sub-scores

    -- Thesis
    thesis              TEXT,                       -- 1-2 sentence thesis at entry
    thesis_intact       INTEGER DEFAULT 1,          -- 0 = flagged for decay

    -- Timing
    created_at          TEXT    NOT NULL DEFAULT (datetime('now')),
    updated_at          TEXT    NOT NULL DEFAULT (datetime('now')),

    FOREIGN KEY (ticker) REFERENCES tickers(symbol)
);

CREATE INDEX IF NOT EXISTS idx_positions_ticker  ON positions(ticker);
CREATE INDEX IF NOT EXISTS idx_positions_status  ON positions(status);
CREATE INDEX IF NOT EXISTS idx_positions_stream  ON positions(stream);

-- ── trades ─────────────────────────────────────────────────────────────────
-- Tracks individual buy/sell events (partial exits create multiple rows).
CREATE TABLE IF NOT EXISTS trades (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    position_id     INTEGER NOT NULL,
    ticker          TEXT    NOT NULL,
    action          TEXT    NOT NULL CHECK(action IN ('buy','sell','partial_sell')),
    trade_date      TEXT    NOT NULL,
    price           REAL    NOT NULL,
    shares          REAL,
    pnl_pct         REAL,                   -- % gain/loss on this lot
    pnl_dollars     REAL,                   -- dollar gain/loss (if shares known)
    r_multiple      REAL,                   -- pnl / initial risk (R)
    notes           TEXT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),

    FOREIGN KEY (position_id) REFERENCES positions(id)
);

CREATE INDEX IF NOT EXISTS idx_trades_position ON trades(position_id);
CREATE INDEX IF NOT EXISTS idx_trades_ticker   ON trades(ticker);

-- ── scores ─────────────────────────────────────────────────────────────────
-- Every time the scoring pipeline runs on a ticker.
CREATE TABLE IF NOT EXISTS scores (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker              TEXT    NOT NULL,
    stream              TEXT    NOT NULL CHECK(stream IN ('position','swing','both')),
    run_date            TEXT    NOT NULL,

    -- Composite
    composite_score     REAL    NOT NULL,
    passed_gate         INTEGER NOT NULL DEFAULT 0,

    -- Sub-scores (position stream)
    fundamentals_score  REAL,
    macro_score         REAL,
    ownership_score     REAL,

    -- Sub-scores (swing stream)
    technical_score     REAL,
    volume_options_score REAL,
    catalyst_score      REAL,

    -- Shared
    sentiment_score     REAL,

    -- Confidence & flags
    confidence_flag     INTEGER DEFAULT 0,  -- 1 = one or more sub-scores < threshold
    risk_filter_passed  INTEGER DEFAULT 1,  -- 0 = blocked by risk filter
    risk_filter_reason  TEXT,

    -- Full Claude outputs (raw JSON from each agent)
    fundamentals_raw    TEXT,
    technical_raw       TEXT,
    sentiment_raw       TEXT,
    macro_raw           TEXT,

    claude_cost_usd     REAL,               -- approximate cost for this run
    created_at          TEXT    NOT NULL DEFAULT (datetime('now')),

    FOREIGN KEY (ticker) REFERENCES tickers(symbol)
);

CREATE INDEX IF NOT EXISTS idx_scores_ticker   ON scores(ticker);
CREATE INDEX IF NOT EXISTS idx_scores_run_date ON scores(run_date);

-- ── signals ────────────────────────────────────────────────────────────────
-- Raw signal values before conversion to 0-10 scores.
-- Used for attribution analysis.
CREATE TABLE IF NOT EXISTS signals (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker                  TEXT    NOT NULL,
    run_date                TEXT    NOT NULL,

    -- Fundamental signals
    revenue_growth_pct      REAL,
    gross_margin_pct        REAL,
    fcf_yield               REAL,
    debt_to_equity          REAL,
    eps_beat_streak         INTEGER,
    analyst_revision_trend  TEXT,   -- 'up' / 'flat' / 'down'
    insider_buy_count_90d   INTEGER,
    insider_sell_count_90d  INTEGER,
    inst_ownership_chg_pct  REAL,

    -- Technical signals
    price_vs_20ema          REAL,   -- % above/below
    price_vs_200ema         REAL,
    rsi_14                  REAL,
    macd_histogram          REAL,
    rel_volume              REAL,   -- today vol / 20d avg vol
    setup_type              TEXT,   -- 'breakout'/'pullback'/'range'/'breakdown'

    -- Options/volume signals
    unusual_call_volume     INTEGER,
    put_call_ratio          REAL,
    short_interest_pct      REAL,

    -- Sentiment signals
    reddit_mention_count    INTEGER,
    reddit_mention_velocity REAL,   -- % change vs 7d avg
    reddit_signal_quality   REAL,   -- 0-10 from sentiment agent
    news_sentiment          TEXT,   -- 'positive'/'neutral'/'negative'
    -- Social (Stocktwits) — replaces Reddit; reddit_* columns kept for old rows
    social_message_count    INTEGER,
    social_msgs_per_hour    REAL,
    social_bull_ratio       REAL,   -- bullish / (bullish + bearish), self-tagged
    social_spike_ratio      REAL,   -- msgs/hour vs the ticker's trailing median

    -- Catalyst
    days_to_earnings        INTEGER,
    catalyst_detected       INTEGER DEFAULT 0,
    catalyst_description    TEXT,

    created_at TEXT NOT NULL DEFAULT (datetime('now')),

    FOREIGN KEY (ticker) REFERENCES tickers(symbol)
);

CREATE INDEX IF NOT EXISTS idx_signals_ticker   ON signals(ticker);
CREATE INDEX IF NOT EXISTS idx_signals_run_date ON signals(run_date);

-- ── outcomes ───────────────────────────────────────────────────────────────
-- Written when a position closes. Links back to the entry scores.
-- This is the ground truth for attribution analysis.
CREATE TABLE IF NOT EXISTS outcomes (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    position_id         INTEGER NOT NULL UNIQUE,
    ticker              TEXT    NOT NULL,
    stream              TEXT    NOT NULL,

    -- Result
    outcome             TEXT    NOT NULL CHECK(outcome IN ('win','loss','breakeven')),
    pnl_pct             REAL    NOT NULL,
    r_multiple          REAL,
    hold_days           INTEGER,

    -- What triggered exit
    exit_reason         TEXT    NOT NULL,

    -- Scores at entry (copied for easy querying)
    entry_composite     REAL,
    entry_fundamentals  REAL,
    entry_technical     REAL,
    entry_sentiment     REAL,
    entry_macro         REAL,
    entry_ownership     REAL,
    entry_volume_opts   REAL,
    entry_catalyst      REAL,

    -- Whether the thesis was correct
    thesis_was_correct  INTEGER,    -- 1/0/NULL
    thesis_invalidation TEXT,       -- description if thesis broke down

    closed_at           TEXT    NOT NULL DEFAULT (datetime('now')),

    FOREIGN KEY (position_id) REFERENCES positions(id)
);

CREATE INDEX IF NOT EXISTS idx_outcomes_stream  ON outcomes(stream);
CREATE INDEX IF NOT EXISTS idx_outcomes_outcome ON outcomes(outcome);

-- ── exit_log ───────────────────────────────────────────────────────────────
-- Every exit trigger event, including ones that didn't close the position.
CREATE TABLE IF NOT EXISTS exit_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    position_id     INTEGER NOT NULL,
    ticker          TEXT    NOT NULL,
    trigger_type    TEXT    NOT NULL,   -- 'hard'/'soft'/'thesis_decay'
    trigger_name    TEXT    NOT NULL,   -- 'stop_loss'/'target_1'/'score_drop'/etc.
    trigger_date    TEXT    NOT NULL,
    price_at_trigger REAL,
    action_taken    TEXT    NOT NULL,   -- 'full_exit'/'partial_exit'/'alert_sent'/'hold'
    detail          TEXT,               -- human-readable explanation
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),

    FOREIGN KEY (position_id) REFERENCES positions(id)
);

-- ── weight_history ─────────────────────────────────────────────────────────
-- Snapshot of weights at each monthly recalibration.
CREATE TABLE IF NOT EXISTS weight_history (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    stream          TEXT    NOT NULL CHECK(stream IN ('position','swing')),
    effective_date  TEXT    NOT NULL,

    -- Position weights
    fundamentals_w  REAL,
    macro_w         REAL,
    ownership_w     REAL,

    -- Swing weights
    technical_w     REAL,
    volume_opts_w   REAL,
    catalyst_w      REAL,

    -- Shared
    sentiment_w     REAL,

    -- Why it changed
    rationale       TEXT,
    win_rate_at_change REAL,
    expectancy_at_change REAL,

    created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- ── system_log ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS system_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_date        TEXT    NOT NULL,
    run_type        TEXT    NOT NULL,   -- 'daily'/'exit_check'/'rescore'/'test'
    status          TEXT    NOT NULL CHECK(status IN ('success','partial','failed')),
    tickers_run     INTEGER DEFAULT 0,
    tickers_passed  INTEGER DEFAULT 0,
    claude_calls    INTEGER DEFAULT 0,
    claude_cost_usd REAL    DEFAULT 0.0,
    duration_secs   REAL,
    error_message   TEXT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
);

-- ── llm_calls ──────────────────────────────────────────────────────────────
-- One row per Claude request (observability: cost, latency, failures)
CREATE TABLE IF NOT EXISTS llm_calls (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    agent               TEXT,
    model               TEXT    NOT NULL,
    context             TEXT    NOT NULL DEFAULT 'live',  -- live | backtest | eval | research
    status              TEXT    NOT NULL,                 -- ok | api_error | refusal | max_tokens | parse_error | validation_error
    input_tokens        INTEGER DEFAULT 0,
    output_tokens       INTEGER DEFAULT 0,
    cache_read_tokens   INTEGER DEFAULT 0,
    cache_write_tokens  INTEGER DEFAULT 0,
    cost_usd            REAL    DEFAULT 0.0,
    latency_ms          REAL,
    from_local_cache    INTEGER DEFAULT 0,
    batch               INTEGER DEFAULT 0,
    request_id          TEXT,
    error_message       TEXT,
    created_at          TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_created ON llm_calls(created_at);

-- ── agent_traces ───────────────────────────────────────────────────────────
-- Step-by-step trace of each research-agent run (tool calls + final memo)
CREATE TABLE IF NOT EXISTS agent_traces (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT    NOT NULL,
    ticker          TEXT    NOT NULL,
    step            INTEGER NOT NULL,
    event_type      TEXT    NOT NULL,   -- tool_call | tool_result | memo | error | budget_exhausted
    tool_name       TEXT,
    payload         TEXT,               -- JSON
    created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_agent_traces_run ON agent_traces(run_id);

"""


# ── Initialisation ─────────────────────────────────────────────────────────

# Columns added after the original schema: (table, column, type).
# CREATE TABLE IF NOT EXISTS won't add them to an existing database, so
# init_db() adds any that are missing.
MIGRATIONS: list[tuple[str, str, str]] = [
    ("signals", "social_message_count", "INTEGER"),
    ("signals", "social_msgs_per_hour", "REAL"),
    ("signals", "social_bull_ratio", "REAL"),
    ("signals", "social_spike_ratio", "REAL"),
]


def _apply_migrations(conn: sqlite3.Connection) -> None:
    """Add any MIGRATIONS columns missing from an existing database."""
    for table, column, col_type in MIGRATIONS:
        existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")
            logger.info("[db] migrated: added %s.%s", table, column)


def init_db() -> None:
    """Create all tables if they don't exist and apply column migrations. Safe to call repeatedly."""
    with get_connection() as conn:
        conn.executescript(SCHEMA)
        _apply_migrations(conn)
    logger.info(f"[db] Database initialised at {DB_PATH}")


# ── Ticker helpers ─────────────────────────────────────────────────────────

def upsert_ticker(symbol: str, company_name: str = None,
                  sector: str = None, market_cap: float = None) -> None:
    sql = """
        INSERT INTO tickers (symbol, company_name, sector, market_cap)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(symbol) DO UPDATE SET
            company_name = excluded.company_name,
            sector       = excluded.sector,
            market_cap   = excluded.market_cap
    """
    with get_connection() as conn:
        conn.execute(sql, (symbol.upper(), company_name, sector, market_cap))


def get_active_tickers() -> list[str]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT symbol FROM tickers WHERE is_active = 1 ORDER BY symbol"
        ).fetchall()
    return [r["symbol"] for r in rows]


# ── Position helpers ───────────────────────────────────────────────────────

def insert_position(
    ticker: str,
    stream: str,
    entry_date: str,
    entry_price: float,
    stop_loss: float,
    target_1: float,
    entry_score: float,
    thesis: str,
    target_2: float = None,
    shares: float = None,
    entry_score_detail: dict = None,
) -> int:
    """Insert a new open position. Returns the new position id."""
    sql = """
        INSERT INTO positions (
            ticker, stream, entry_date, entry_price, shares,
            stop_loss, target_1, target_2,
            entry_score, entry_score_detail, thesis
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    detail_json = json.dumps(entry_score_detail) if entry_score_detail else None
    with get_connection() as conn:
        cur = conn.execute(sql, (
            ticker.upper(), stream, entry_date, entry_price, shares,
            stop_loss, target_1, target_2,
            entry_score, detail_json, thesis,
        ))
        return cur.lastrowid


def get_open_positions(stream: str = None) -> list[sqlite3.Row]:
    """Return all open positions, optionally filtered by stream."""
    sql = "SELECT * FROM positions WHERE status = 'open'"
    params = []
    if stream:
        sql += " AND stream = ?"
        params.append(stream)
    sql += " ORDER BY entry_date DESC"
    with get_connection() as conn:
        return conn.execute(sql, params).fetchall()


def update_position(position_id: int, **kwargs) -> None:
    """Generic update — pass column=value kwargs."""
    kwargs["updated_at"] = datetime.utcnow().isoformat()
    cols = ", ".join(f"{k} = ?" for k in kwargs)
    vals = list(kwargs.values()) + [position_id]
    with get_connection() as conn:
        conn.execute(f"UPDATE positions SET {cols} WHERE id = ?", vals)


def close_position(
    position_id: int,
    exit_date: str,
    exit_price: float,
    exit_reason: str,
) -> None:
    update_position(
        position_id,
        status="closed",
        exit_date=exit_date,
        exit_price=exit_price,
        exit_reason=exit_reason,
    )


# ── Trade helpers ──────────────────────────────────────────────────────────

def insert_trade(
    position_id: int,
    ticker: str,
    action: str,
    trade_date: str,
    price: float,
    shares: float = None,
    pnl_pct: float = None,
    pnl_dollars: float = None,
    r_multiple: float = None,
    notes: str = None,
) -> int:
    sql = """
        INSERT INTO trades (
            position_id, ticker, action, trade_date, price,
            shares, pnl_pct, pnl_dollars, r_multiple, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    with get_connection() as conn:
        cur = conn.execute(sql, (
            position_id, ticker.upper(), action, trade_date, price,
            shares, pnl_pct, pnl_dollars, r_multiple, notes,
        ))
        return cur.lastrowid


def get_shares_sold(position_id: int) -> float:
    """Sum of shares already sold (sell/partial_sell trades) for a position. Returns 0.0 if none."""
    with get_connection() as conn:
        row = conn.execute(
            """SELECT COALESCE(SUM(shares), 0) as total FROM trades
               WHERE position_id = ? AND action IN ('sell', 'partial_sell')
               AND shares IS NOT NULL""",
            (position_id,),
        ).fetchone()
        return float(row["total"])


# ── Score helpers ──────────────────────────────────────────────────────────

def insert_score(
    ticker: str,
    stream: str,
    run_date: str,
    composite_score: float,
    passed_gate: bool,
    sub_scores: dict,
    raw_outputs: dict = None,
    claude_cost_usd: float = None,
    risk_filter_passed: bool = True,
    risk_filter_reason: str = None,
) -> int:
    confidence_flag = int(any(
        v is not None and v < 4.0
        for v in sub_scores.values()
    ))
    sql = """
        INSERT INTO scores (
            ticker, stream, run_date, composite_score, passed_gate,
            fundamentals_score, macro_score, ownership_score,
            technical_score, volume_options_score, catalyst_score, sentiment_score,
            confidence_flag, risk_filter_passed, risk_filter_reason,
            fundamentals_raw, technical_raw, sentiment_raw, macro_raw,
            claude_cost_usd
        ) VALUES (
            ?,?,?,?,?,
            ?,?,?,
            ?,?,?,?,
            ?,?,?,
            ?,?,?,?,
            ?
        )
    """
    raw = raw_outputs or {}
    with get_connection() as conn:
        cur = conn.execute(sql, (
            ticker.upper(), stream, run_date,
            round(composite_score, 2), int(passed_gate),
            sub_scores.get("fundamentals"), sub_scores.get("macro"),
            sub_scores.get("ownership"),
            sub_scores.get("technical"), sub_scores.get("volume_options"),
            sub_scores.get("catalyst"), sub_scores.get("sentiment"),
            confidence_flag, int(risk_filter_passed), risk_filter_reason,
            raw.get("fundamentals"), raw.get("technical"),
            raw.get("sentiment"), raw.get("macro"),
            claude_cost_usd,
        ))
        return cur.lastrowid


def get_latest_score(ticker: str, stream: str) -> Optional[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            """SELECT * FROM scores
               WHERE ticker = ? AND stream = ?
               ORDER BY run_date DESC LIMIT 1""",
            (ticker.upper(), stream),
        ).fetchone()


def get_recent_passed_scores(stream: str = None, lookback_days: int = 1) -> list[sqlite3.Row]:
    """Return scores that cleared the gate within the lookback window, best first."""
    sql = """
        SELECT * FROM scores
        WHERE passed_gate = 1 AND date(run_date) >= date('now', ?)
    """
    params = [f"-{lookback_days} days"]
    if stream:
        sql += " AND stream = ?"
        params.append(stream)
    sql += " ORDER BY composite_score DESC"
    with get_connection() as conn:
        return conn.execute(sql, params).fetchall()


# ── Signal helpers ─────────────────────────────────────────────────────────

def insert_signals(ticker: str, run_date: str, signals: dict) -> int:
    signals = {k.lower(): v for k, v in signals.items()}
    signals["ticker"]   = ticker.upper()
    signals["run_date"] = run_date
    cols   = ", ".join(signals.keys())
    placeholders = ", ".join("?" for _ in signals)
    sql = f"INSERT INTO signals ({cols}) VALUES ({placeholders})"
    with get_connection() as conn:
        cur = conn.execute(sql, list(signals.values()))
        return cur.lastrowid


# ── Outcome helpers ────────────────────────────────────────────────────────

def insert_outcome(
    position_id: int,
    ticker: str,
    stream: str,
    outcome: str,
    pnl_pct: float,
    exit_reason: str,
    r_multiple: float = None,
    hold_days: int = None,
    entry_scores: dict = None,
    thesis_was_correct: bool = None,
    thesis_invalidation: str = None,
) -> int:
    es = entry_scores or {}
    sql = """
        INSERT OR IGNORE INTO outcomes (
            position_id, ticker, stream, outcome, pnl_pct, r_multiple,
            hold_days, exit_reason,
            entry_composite, entry_fundamentals, entry_technical,
            entry_sentiment, entry_macro, entry_ownership,
            entry_volume_opts, entry_catalyst,
            thesis_was_correct, thesis_invalidation
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """
    with get_connection() as conn:
        cur = conn.execute(sql, (
            position_id, ticker.upper(), stream, outcome,
            round(pnl_pct, 4), r_multiple, hold_days, exit_reason,
            es.get("composite"), es.get("fundamentals"), es.get("technical"),
            es.get("sentiment"), es.get("macro"), es.get("ownership"),
            es.get("volume_options"), es.get("catalyst"),
            int(thesis_was_correct) if thesis_was_correct is not None else None,
            thesis_invalidation,
        ))
        return cur.lastrowid


# ── Exit log helpers ───────────────────────────────────────────────────────

def log_exit_trigger(
    position_id: int,
    ticker: str,
    trigger_type: str,
    trigger_name: str,
    action_taken: str,
    price_at_trigger: float = None,
    detail: str = None,
) -> None:
    sql = """
        INSERT INTO exit_log (
            position_id, ticker, trigger_type, trigger_name,
            trigger_date, price_at_trigger, action_taken, detail
        ) VALUES (?,?,?,?,?,?,?,?)
    """
    with get_connection() as conn:
        conn.execute(sql, (
            position_id, ticker.upper(), trigger_type, trigger_name,
            datetime.utcnow().date().isoformat(),
            price_at_trigger, action_taken, detail,
        ))


def get_recent_exit_log(lookback_days: int = 7) -> list[sqlite3.Row]:
    """Return exit_log rows within the lookback window, most recent first."""
    with get_connection() as conn:
        return conn.execute(
            """SELECT * FROM exit_log
               WHERE date(trigger_date) >= date('now', ?)
               ORDER BY trigger_date DESC""",
            (f"-{lookback_days} days",),
        ).fetchall()


# ── Performance queries ────────────────────────────────────────────────────

def get_win_rate(stream: str = None, lookback_days: int = 90) -> dict:
    """Returns win rate stats for the given stream and lookback window."""
    base = """
        SELECT outcome, COUNT(*) as cnt, AVG(pnl_pct) as avg_pnl, AVG(r_multiple) as avg_r
        FROM outcomes
        WHERE date(closed_at) >= date('now', ?)
    """
    params = [f"-{lookback_days} days"]
    if stream:
        base += " AND stream = ?"
        params.append(stream)
    base += " GROUP BY outcome"

    with get_connection() as conn:
        rows = conn.execute(base, params).fetchall()

    result = {"win": 0, "loss": 0, "breakeven": 0, "total": 0,
              "avg_win_pnl": None, "avg_loss_pnl": None, "win_rate": None}
    for row in rows:
        result[row["outcome"]] = row["cnt"]
        result["total"] += row["cnt"]
        if row["outcome"] == "win":
            result["avg_win_pnl"] = row["avg_pnl"]
            result["avg_win_r"]   = row["avg_r"]
        if row["outcome"] == "loss":
            result["avg_loss_pnl"] = row["avg_pnl"]
            result["avg_loss_r"]   = row["avg_r"]

    if result["total"] > 0:
        result["win_rate"] = round(result["win"] / result["total"], 3)
    return result


def get_expectancy(stream: str = None, lookback_days: int = 90) -> Optional[float]:
    """Expectancy = (win_rate × avg_win) - (loss_rate × avg_loss). Returns None if < 10 trades."""
    stats = get_win_rate(stream, lookback_days)
    if stats["total"] < 10:
        return None
    wr = stats["win_rate"]
    lr = 1 - wr
    avg_win  = stats.get("avg_win_pnl") or 0
    avg_loss = abs(stats.get("avg_loss_pnl") or 0)
    return round((wr * avg_win) - (lr * avg_loss), 4)


def get_signal_attribution(stream: str = None, lookback_days: int = 90) -> dict:
    """
    Average each entry_* sub-score in `outcomes`, split by outcome (win/loss/breakeven),
    over the given lookback window. Used to see which signals correlate with wins.

    Returns {outcome: {sub_score_name: avg_value, ...}, ...}
    """
    sub_score_cols = [
        "entry_composite", "entry_fundamentals", "entry_technical",
        "entry_sentiment", "entry_macro", "entry_ownership",
        "entry_volume_opts", "entry_catalyst",
    ]
    avg_cols = ", ".join(f"AVG({c}) as {c}" for c in sub_score_cols)
    sql = f"""
        SELECT outcome, COUNT(*) as cnt, {avg_cols}
        FROM outcomes
        WHERE date(closed_at) >= date('now', ?)
    """
    params = [f"-{lookback_days} days"]
    if stream:
        sql += " AND stream = ?"
        params.append(stream)
    sql += " GROUP BY outcome"

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    result = {}
    for row in rows:
        result[row["outcome"]] = {
            "count": row["cnt"],
            **{c: row[c] for c in sub_score_cols},
        }
    return result


def get_latest_weight_change(stream: str) -> Optional[sqlite3.Row]:
    """Return the most recent weight_history row for *stream*, or None if never recalibrated."""
    with get_connection() as conn:
        return conn.execute(
            """SELECT * FROM weight_history
               WHERE stream = ?
               ORDER BY effective_date DESC LIMIT 1""",
            (stream,),
        ).fetchone()


# ── System log ─────────────────────────────────────────────────────────────

def log_run(
    run_type: str,
    status: str,
    tickers_run: int = 0,
    tickers_passed: int = 0,
    claude_calls: int = 0,
    claude_cost_usd: float = 0.0,
    duration_secs: float = None,
    error_message: str = None,
) -> None:
    sql = """
        INSERT INTO system_log (
            run_date, run_type, status,
            tickers_run, tickers_passed, claude_calls,
            claude_cost_usd, duration_secs, error_message
        ) VALUES (?,?,?,?,?,?,?,?,?)
    """
    with get_connection() as conn:
        conn.execute(sql, (
            datetime.utcnow().date().isoformat(), run_type, status,
            tickers_run, tickers_passed, claude_calls,
            round(claude_cost_usd, 4), duration_secs, error_message,
        ))


def get_social_rate_history(ticker: str, lookback_days: int = 30) -> list[float]:
    """Trailing Stocktwits messages-per-hour readings for a ticker (baseline for spike detection)."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT social_msgs_per_hour FROM signals
               WHERE ticker = ? AND social_msgs_per_hour IS NOT NULL
                 AND date(run_date) >= date('now', ?)
               ORDER BY run_date""",
            (ticker.upper(), f"-{lookback_days} days"),
        ).fetchall()
    return [float(r[0]) for r in rows]


# ── LLM observability helpers ──────────────────────────────────────────────

def insert_llm_call(
    model: str,
    status: str,
    agent: Optional[str] = None,
    context: str = "live",
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cost_usd: float = 0.0,
    latency_ms: Optional[float] = None,
    from_local_cache: bool = False,
    batch: bool = False,
    request_id: Optional[str] = None,
    error_message: Optional[str] = None,
) -> int:
    """Record one Claude request. Returns the new row id."""
    sql = """
        INSERT INTO llm_calls (
            agent, model, context, status,
            input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
            cost_usd, latency_ms, from_local_cache, batch, request_id, error_message
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """
    with get_connection() as conn:
        cur = conn.execute(sql, (
            agent, model, context, status,
            input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
            round(cost_usd or 0.0, 6), latency_ms, int(from_local_cache), int(batch),
            request_id, (error_message or None) and error_message[:500],
        ))
        return cur.lastrowid


def update_llm_call_status(call_id: int, status: str, error_message: Optional[str] = None) -> None:
    """Mark a recorded call as failed downstream (e.g. JSON parse or schema validation)."""
    with get_connection() as conn:
        conn.execute(
            "UPDATE llm_calls SET status = ?, error_message = ? WHERE id = ?",
            (status, (error_message or None) and error_message[:500], call_id),
        )


def get_llm_calls(lookback_days: int = 30, context: Optional[str] = None) -> list[sqlite3.Row]:
    """Return recorded Claude calls within the lookback window, newest first."""
    sql = "SELECT * FROM llm_calls WHERE date(created_at) >= date('now', ?)"
    params: list = [f"-{lookback_days} days"]
    if context:
        sql += " AND context = ?"
        params.append(context)
    sql += " ORDER BY created_at DESC"
    with get_connection() as conn:
        return conn.execute(sql, params).fetchall()


def insert_agent_trace(
    run_id: str,
    ticker: str,
    step: int,
    event_type: str,
    tool_name: Optional[str] = None,
    payload: Optional[dict] = None,
) -> None:
    """Append one step of a research-agent run to the trace log."""
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO agent_traces (run_id, ticker, step, event_type, tool_name, payload)
               VALUES (?,?,?,?,?,?)""",
            (run_id, ticker.upper(), step, event_type, tool_name,
             json.dumps(payload, default=str) if payload is not None else None),
        )


def get_agent_traces(run_id: Optional[str] = None, limit_runs: int = 20) -> list[sqlite3.Row]:
    """Return trace rows for one run, or for the most recent `limit_runs` runs."""
    with get_connection() as conn:
        if run_id:
            return conn.execute(
                "SELECT * FROM agent_traces WHERE run_id = ? ORDER BY step, id", (run_id,)
            ).fetchall()
        return conn.execute(
            """SELECT * FROM agent_traces WHERE run_id IN (
                   SELECT run_id FROM agent_traces GROUP BY run_id
                   ORDER BY MAX(id) DESC LIMIT ?)
               ORDER BY run_id, step, id""",
            (limit_runs,),
        ).fetchall()


# ── CLI: initialise + smoke-test ───────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    init_db()
    print("[db] Schema created successfully.\n")

    # Smoke test — insert and query a ticker
    upsert_ticker("AAPL", "Apple Inc.", "Technology", 3_000_000_000_000)
    upsert_ticker("NVDA", "NVIDIA Corporation", "Technology", 2_500_000_000_000)
    tickers = get_active_tickers()
    print(f"[db] Active tickers: {tickers}")

    # Insert a dummy position
    pos_id = insert_position(
        ticker="NVDA", stream="position",
        entry_date=date.today().isoformat(),
        entry_price=875.00,
        stop_loss=765.00,      # ~12.5% below
        target_1=1050.00,      # ~20% above
        target_2=1225.00,      # ~40% above
        entry_score=7.8,
        thesis="AI infrastructure cycle intact; margins expanding; institutional accumulation on dips.",
        entry_score_detail={
            "fundamentals": 8.2, "macro": 7.5,
            "ownership": 8.0,    "sentiment": 7.2,
        },
    )
    print(f"[db] Inserted position id={pos_id}")

    # Insert trade
    insert_trade(pos_id, "NVDA", "buy", date.today().isoformat(), 875.00, shares=10)
    print("[db] Inserted buy trade")

    # Insert score
    insert_score(
        ticker="NVDA", stream="position",
        run_date=date.today().isoformat(),
        composite_score=7.8,
        passed_gate=True,
        sub_scores={"fundamentals": 8.2, "macro": 7.5, "ownership": 8.0, "sentiment": 7.2},
        claude_cost_usd=0.04,
    )
    print("[db] Inserted score")

    # Check open positions
    open_pos = get_open_positions()
    print(f"[db] Open positions: {len(open_pos)}")

    print("\n[db] All checks passed.")
