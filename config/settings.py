"""
config/settings.py
──────────────────
Central configuration. Every other module imports from here.
Never hardcode keys or thresholds anywhere else.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ── Load .env ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


# ── API Keys ───────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY    = os.getenv("ANTHROPIC_API_KEY", "")
REDDIT_CLIENT_ID     = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT    = os.getenv("REDDIT_USER_AGENT", "InvestingBot/1.0")
FMP_API_KEY          = os.getenv("FMP_API_KEY", "")
NEWS_API_KEY         = os.getenv("NEWS_API_KEY", "")
UNUSUAL_WHALES_KEY   = os.getenv("UNUSUAL_WHALES_API_KEY", "")
POLYGON_API_KEY      = os.getenv("POLYGON_API_KEY", "")
NIMBLE_API_KEY       = os.getenv("NIMBLE_API_KEY", "")


# ── Paths ──────────────────────────────────────────────────────────────────
DB_PATH            = BASE_DIR / os.getenv("DB_PATH", "data/investing.db")
LOGS_DIR           = BASE_DIR / "logs"
OUTPUTS_DIR        = BASE_DIR / "outputs"
CHARTS_DIR         = OUTPUTS_DIR / "charts"
REPORTS_DIR        = OUTPUTS_DIR / "reports"
DATA_RAW_DIR       = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROMPTS_DIR        = BASE_DIR / "prompts"

# Ensure directories exist at import time
for _dir in [LOGS_DIR, CHARTS_DIR, REPORTS_DIR, DATA_RAW_DIR, DATA_PROCESSED_DIR,
             BASE_DIR / "data" / "llm_cache", BASE_DIR / "outputs" / "backtests",
             BASE_DIR / "outputs" / "evals", BASE_DIR / "evals" / "datasets"]:
    _dir.mkdir(parents=True, exist_ok=True)


# ── Claude model ───────────────────────────────────────────────────────────
CLAUDE_MODEL      = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
# Current models think before answering and thinking tokens count toward
# max_tokens, so this needs headroom beyond the ~300-token JSON answer.
CLAUDE_MAX_TOKENS = 8000
# Effort controls thinking depth / token spend: low | medium | high | xhigh | max
CLAUDE_EFFORT     = os.getenv("CLAUDE_EFFORT", "medium")

# Per-model pricing, USD per million tokens: (input, output, cache_read).
# Batch API requests are billed at 50% of these rates.
MODEL_PRICING: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5":   (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5":  (0.10,  0.50, 0.01),
    "claude-sonnet-4-6": (3.00, 15.00, 0.30),
}
BATCH_DISCOUNT = 0.50

# Models compared by the eval suite (cheapest first)
EVAL_MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"]

# Server-side refusal fallback (live Messages API only — not supported on Batches)
CLAUDE_ENABLE_FALLBACK = True

# Back-compat: cost constants for the default model
CLAUDE_INPUT_COST_PER_M  = MODEL_PRICING.get(CLAUDE_MODEL, (4.00, 20.00, 0.20))[0]
CLAUDE_OUTPUT_COST_PER_M = MODEL_PRICING.get(CLAUDE_MODEL, (4.00, 20.00, 0.20))[1]

# Local response cache — makes backtest / eval reruns free and reproducible
LLM_CACHE_DIR = BASE_DIR / "data" / "llm_cache"


# ── Backtest ───────────────────────────────────────────────────────────────
# Price history needed before the first decision date (200 EMA + warm-up)
BACKTEST_LOOKBACK_DAYS   = 320
# Decisions are made every N trading days per ticker (weekly by default)
BACKTEST_DECISION_EVERY  = 5
# Out-of-sample window for LLM scoring. Dates before this may be inside the
# model's training data, so LLM results there would be contaminated.
BACKTEST_OOS_START       = os.getenv("BACKTEST_OOS_START", "2026-07-01")
# In-sample window used for the (free) rules baseline only
BACKTEST_IS_START        = "2024-01-01"
BACKTEST_BENCHMARK       = "SPY"
BACKTEST_RANDOM_TRIALS   = 1000
BACKTEST_RESULTS_DIR     = BASE_DIR / "outputs" / "backtests"

# Position-stream backtest: point-in-time annual fundamentals (FMP free tier = 5
# fiscal years). The free tier also only serves a subset of symbols (HTTP 402
# otherwise), so the universe is the 35 large caps it covers, across sectors.
# Banks/insurers are excluded: gross margin and FCF don't apply to them.
# Paywalled on the free tier (tested 2026-11-17): CRM ORCL QCOM TXN TMO ABT AMGN
# GILD PG MCD HD LOW CAT DE HON UPS COP LIN DOW AVGO IBM RTX MU BMY CVS MDT PM MO
# NEE SLB INTU — add them back on a paid plan.
POSITION_BACKTEST_UNIVERSE = [
    # Technology / internet
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "ADBE", "CSCO", "INTC", "AMD", "NFLX", "UBER",
    # Health care
    "JNJ", "PFE", "ABBV", "UNH",
    # Consumer
    "KO", "PEP", "WMT", "COST", "NKE", "SBUX", "TGT", "DIS",
    # Industrials & autos
    "GE", "LMT", "BA", "FDX", "F", "GM", "TSLA",
    # Energy & telecom
    "XOM", "CVX", "T", "VZ",
]
POSITION_BACKTEST_START  = "2023-01-01"   # needs two visible fiscal years for growth
POSITION_DECISION_EVERY  = 10             # trading days between decision dates (~biweekly)
POSITION_TOP_K           = 5              # "buy the 5 best-scored names" ranking strategy
# Hard stop: never spend more than this on Claude calls in one backtest/eval run
BACKTEST_MAX_COST_USD    = float(os.getenv("BACKTEST_MAX_COST_USD", "10.0"))


# ── Evals ──────────────────────────────────────────────────────────────────
EVAL_DATASETS_DIR        = BASE_DIR / "evals" / "datasets"
EVAL_RESULTS_DIR         = BASE_DIR / "outputs" / "evals"
EVAL_CONSISTENCY_REPEATS = 5
# Relative tolerance when checking a number in a rationale against the input
EVAL_GROUNDING_TOLERANCE = 0.02


# ── Research agent ─────────────────────────────────────────────────────────
RESEARCH_MAX_TOOL_CALLS  = 8      # step budget per research run
RESEARCH_MAX_TOKENS      = 16000
RESEARCH_EFFORT          = "medium"

# ── MCP server (mcp_server.py) ─────────────────────────────────────────────
# Model used by the run_research tool — Haiku keeps a live demo at ~$0.002/memo
MCP_RESEARCH_MODEL    = os.getenv("MCP_RESEARCH_MODEL", "claude-haiku-5-5")
# Live scoring makes ~5 Claude calls per ticker; off unless explicitly enabled
MCP_ALLOW_SCORING     = os.getenv("MCP_ALLOW_SCORING", "0") == "1"
# Hard cap on Claude spend per MCP server process (all paid tools combined)
MCP_MAX_SPEND_USD     = float(os.getenv("MCP_MAX_SPEND_USD", "1.00"))

# Dashboard: set READ_ONLY=1 when hosting publicly (hides forms + run button)
DASHBOARD_READ_ONLY      = os.getenv("READ_ONLY", "0") == "1"


# ── Social sentiment (Stocktwits public stream — no key) ───────────────────
STOCKTWITS_BASE_URL            = "https://api.stocktwits.com/api/2"
STOCKTWITS_TIMEOUT_SECS        = 10
# Trailing readings needed before a messages/hour spike ratio is reported
STOCKTWITS_MIN_BASELINE_POINTS = 5


# ── Reddit scraper (legacy — no longer used by ingestion; Reddit now
#    requires approval for new API apps) ───────────────────────────────────
REDDIT_SUBREDDITS = [
    "wallstreetbets",
    "stocks",
    "investing",
    "options",
    "SecurityAnalysis",
]
REDDIT_POST_LIMIT      = 100   # posts per subreddit per run
REDDIT_MIN_SCORE       = 50    # ignore posts below this upvote threshold
REDDIT_MIN_COMMENTS    = 10    # ignore posts with fewer comments


# ── Watchlist ──────────────────────────────────────────────────────────────
# Seed tickers to always evaluate (add/remove as you like)
WATCHLIST = [
    "AAPL", "MSFT", "NVDA", "TSLA", "AMZN",
    "META", "GOOGL", "AMD", "PLTR", "SOFI",
]

# Max tickers to fully analyse per run (controls API cost)
MAX_TICKERS_PER_RUN = 20


# ── Scoring thresholds ─────────────────────────────────────────────────────

# Position stream weights (must sum to 1.0)
POSITION_WEIGHTS = {
    "fundamentals":  0.35,
    "macro_sector":  0.25,
    "inst_ownership": 0.20,
    "sentiment":     0.20,
}

# Swing stream weights (must sum to 1.0)
SWING_WEIGHTS = {
    "technical":      0.40,
    "volume_options": 0.25,
    "catalyst":       0.20,
    "sentiment":      0.15,
}

# Gate thresholds — plays below these are discarded
POSITION_SCORE_GATE = 7.0
SWING_SCORE_GATE    = 6.5

# A sub-score below this triggers a low-confidence flag
LOW_CONFIDENCE_THRESHOLD = 4.0


# ── Exit rules — position plays ────────────────────────────────────────────
POSITION_STOP_LOSS_PCT      = 0.12   # 12% below entry
POSITION_TARGET_1_PCT       = 0.20   # first partial exit at +20%
POSITION_TARGET_2_PCT       = 0.40   # second partial exit at +40%
POSITION_PARTIAL_SELL_FRAC  = 0.33   # sell 1/3 at each target
POSITION_TIME_STOP_DAYS     = 75     # exit if no material move in 75 days
POSITION_RESCORE_INTERVAL   = 7      # re-run agents every 7 days
POSITION_MIN_SCORE_HOLD     = 5.0    # exit if re-score drops below this

# ── Exit rules — swing plays ───────────────────────────────────────────────
SWING_STOP_LOSS_PCT         = 0.06   # 6% below entry
SWING_TARGET_PCT            = 0.12   # primary target +12%
SWING_TIME_STOP_DAYS        = 5      # exit if no move in 5 trading days
SWING_TRAILING_STOP_TRIGGER = 0.08   # activate trailing stop once up 8%
SWING_TRAILING_STOP_PCT     = 0.04   # trail 4% below high-water mark
SWING_EARNINGS_BUFFER_DAYS  = 2      # exit this many days before earnings
SWING_RESCORE_INTERVAL_DAYS = 1      # re-run agents every trading day
SWING_MIN_SCORE_HOLD        = 5.0    # exit if re-score drops below this

# Outcome classification — used when a position closes
OUTCOME_BREAKEVEN_THRESHOLD_PCT = 0.005   # |pnl_pct| below this = 'breakeven'


# ── Risk filters (applied after scoring) ──────────────────────────────────
MIN_AVG_DAILY_VOLUME        = 500_000   # shares — below this = illiquid
MAX_SHORT_INTEREST_PCT      = 0.40      # 40% short interest = risk flag
EARNINGS_PROXIMITY_DAYS     = 3         # flag if earnings within N days


# ── Performance tracking ───────────────────────────────────────────────────
EXPECTANCY_MIN_TRADES       = 10    # don't display expectancy until N trades
ATTRIBUTION_LOOKBACK_DAYS   = 90    # window for signal attribution analysis
WEIGHT_RECAL_INTERVAL_DAYS  = 30    # how often to suggest weight recalibration


# ── Validation helper ──────────────────────────────────────────────────────
def validate_config() -> list[str]:
    """Return a list of missing required keys. Empty list = all good."""
    required = {
        "ANTHROPIC_API_KEY":    ANTHROPIC_API_KEY,
        "FMP_API_KEY":          FMP_API_KEY,
    }
    return [k for k, v in required.items() if not v]


if __name__ == "__main__":
    missing = validate_config()
    if missing:
        print(f"[config] WARNING — missing keys: {', '.join(missing)}")
    else:
        print("[config] All required keys present.")
    print(f"[config] DB path: {DB_PATH}")
    print(f"[config] Position gate: {POSITION_SCORE_GATE}  |  Swing gate: {SWING_SCORE_GATE}")
