"""
dashboard.py
────────────
Local Streamlit UI — view new plays, open positions, exits, and performance,
record a new position, or trigger a full pipeline run.

Usage:
    streamlit run dashboard.py
"""

import sys
from datetime import date
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import (
    MAX_TICKERS_PER_RUN,
    POSITION_MIN_SCORE_HOLD,
    POSITION_RESCORE_INTERVAL,
    POSITION_SCORE_GATE,
    POSITION_STOP_LOSS_PCT,
    POSITION_TARGET_1_PCT,
    POSITION_TARGET_2_PCT,
    POSITION_TIME_STOP_DAYS,
    POSITION_WEIGHTS,
    SWING_EARNINGS_BUFFER_DAYS,
    SWING_MIN_SCORE_HOLD,
    SWING_RESCORE_INTERVAL_DAYS,
    SWING_SCORE_GATE,
    SWING_STOP_LOSS_PCT,
    SWING_TARGET_PCT,
    SWING_TIME_STOP_DAYS,
    SWING_TRAILING_STOP_PCT,
    SWING_TRAILING_STOP_TRIGGER,
    SWING_WEIGHTS,
    WATCHLIST,
    DASHBOARD_READ_ONLY,
)
from src.pipeline import run_pipeline
from src.reporting import dashboard_views, excel_report
from src.utils.database import (
    get_open_positions,
    get_recent_exit_log,
    get_recent_passed_scores,
    insert_position,
    upsert_ticker,
)

st.set_page_config(page_title="Investing System", layout="wide")

EXIT_LOG_LOOKBACK_DAYS = 7


@st.cache_data(ttl=60)
def _load_new_plays():
    return excel_report._new_plays_df(get_recent_passed_scores())


@st.cache_data(ttl=60)
def _load_open_positions():
    return excel_report._open_positions_df(get_open_positions())


@st.cache_data(ttl=60)
def _load_exit_log():
    rows = get_recent_exit_log(lookback_days=EXIT_LOG_LOOKBACK_DAYS)
    return excel_report._exit_log_df(rows, EXIT_LOG_LOOKBACK_DAYS)


@st.cache_data(ttl=60)
def _load_performance():
    return excel_report._performance_df()


@st.cache_data(ttl=60)
def _load_attribution():
    return excel_report._attribution_df()


@st.cache_data(ttl=60)
def _load_weights():
    return excel_report._weights_df()


@st.cache_data(ttl=60)
def _load_counts():
    """Raw row counts (not the display dataframes, which use placeholder rows when empty)."""
    return (
        len(get_recent_passed_scores()),
        len(get_open_positions()),
        len(get_recent_exit_log(lookback_days=EXIT_LOG_LOOKBACK_DAYS)),
    )


def _refresh_all():
    st.cache_data.clear()


st.title("Investing System")

if DASHBOARD_READ_ONLY:
    st.caption("Read-only demo: pipeline runs and position entry are disabled.")
col1, col2, col3 = st.columns([1, 1, 3])
with col1:
    if not DASHBOARD_READ_ONLY and st.button("Run Full Pipeline", type="primary"):
        with st.spinner("Ingesting, scoring, checking exits, generating report..."):
            summary = run_pipeline()
        _refresh_all()
        st.success(
            f"Scored {summary['tickers_run']} tickers — "
            f"{summary['tickers_passed']} new play(s), "
            f"{summary['exits_triggered']} exit(s), "
            f"~${summary['claude_cost_usd']:.4f} spent."
        )
        if summary["errors"]:
            st.warning(f"{len(summary['errors'])} error(s): {summary['errors']}")
        st.rerun()
with col2:
    if st.button("Refresh Prices"):
        _load_open_positions.clear()
        st.rerun()

tabs = st.tabs([
    "Overview", "New Plays", "Open Positions", "Exit Log",
    "Performance", "Attribution", "Weights",
    "Backtest", "Evals", "Observability", "Research", "Help",
])

new_plays = _load_new_plays()
open_positions = _load_open_positions()
exit_log = _load_exit_log()
weights = _load_weights()

with tabs[0]:
    st.subheader("Summary")
    new_play_count, open_position_count, exit_count = _load_counts()
    c1, c2, c3 = st.columns(3)
    c1.metric("New plays (gated)", new_play_count)
    c2.metric("Open positions", open_position_count)
    c3.metric(f"Exits (last {EXIT_LOG_LOOKBACK_DAYS} days)", exit_count)
    st.subheader("Weight recalibration")
    st.dataframe(weights, width="stretch")

with tabs[1]:
    st.subheader("New Plays")
    st.dataframe(new_plays, width="stretch")

with tabs[2]:
    st.subheader("Open Positions")
    st.dataframe(open_positions, width="stretch")

    if not DASHBOARD_READ_ONLY:
        with st.expander("Record a new position"):
            with st.form("record_position", clear_on_submit=True):
                ticker = st.text_input("Ticker").upper()
                stream = st.selectbox("Stream", ["position", "swing"])
                entry_date = st.date_input("Entry date", value=date.today())
                entry_price = st.number_input("Entry price", min_value=0.0, step=0.01)
                stop_loss = st.number_input("Stop loss", min_value=0.0, step=0.01)
                target_1 = st.number_input("Target 1", min_value=0.0, step=0.01)
                target_2 = st.number_input("Target 2 (position plays only, optional)",
                                            min_value=0.0, step=0.01, value=0.0)
                shares = st.number_input("Shares (optional)", min_value=0.0, step=1.0, value=0.0)
                entry_score = st.number_input(
                    "Entry score (0-10 — check the New Plays tab for the gated score)",
                    min_value=0.0, max_value=10.0, value=7.0, step=0.1,
                )
                thesis = st.text_area("Thesis")
                submitted = st.form_submit_button("Save position")

                if submitted:
                    if not ticker or entry_price <= 0 or stop_loss <= 0 or target_1 <= 0:
                        st.error("Ticker, entry price, stop loss, and target 1 are required.")
                    else:
                        upsert_ticker(ticker)
                        insert_position(
                            ticker=ticker, stream=stream,
                            entry_date=entry_date.isoformat(), entry_price=entry_price,
                            stop_loss=stop_loss, target_1=target_1,
                            target_2=target_2 or None, shares=shares or None,
                            entry_score=entry_score, thesis=thesis,
                        )
                        _refresh_all()
                        st.success(f"Recorded {ticker}.")
                        st.rerun()

with tabs[3]:
    st.subheader(f"Exit Log (last {EXIT_LOG_LOOKBACK_DAYS} days)")
    st.dataframe(exit_log, width="stretch")

with tabs[4]:
    st.subheader("Performance")
    st.dataframe(_load_performance(), width="stretch")

with tabs[5]:
    st.subheader("Attribution")
    st.dataframe(_load_attribution(), width="stretch")

with tabs[6]:
    st.subheader("Weights")
    st.dataframe(weights, width="stretch")

with tabs[7]:
    dashboard_views.render_backtest()
    st.divider()
    dashboard_views.render_position_backtest()

with tabs[8]:
    dashboard_views.render_evals()

with tabs[9]:
    dashboard_views.render_observability()

with tabs[10]:
    dashboard_views.render_research(read_only=DASHBOARD_READ_ONLY)

with tabs[11]:
    st.subheader("What this app does")
    st.markdown(f"""
This is a two-stream stock screening and position-tracking tool. It uses Claude to score
tickers on your watchlist, but it **never places trades** — it only scores ideas and tracks
positions you enter yourself in your brokerage account.

**The two streams:**

| | Position plays | Swing plays |
|---|---|---|
| Horizon | weeks–months | 2–10 days |
| Gate score | {POSITION_SCORE_GATE} | {SWING_SCORE_GATE} |
| Stop loss | {POSITION_STOP_LOSS_PCT:.0%} below entry | {SWING_STOP_LOSS_PCT:.0%} below entry |
| Targets | +{POSITION_TARGET_1_PCT:.0%} / +{POSITION_TARGET_2_PCT:.0%} (partial exits) | +{SWING_TARGET_PCT:.0%} |
| Time stop | {POSITION_TIME_STOP_DAYS} days | {SWING_TIME_STOP_DAYS} trading days |
| Trailing stop | — | activates at +{SWING_TRAILING_STOP_TRIGGER:.0%}, trails {SWING_TRAILING_STOP_PCT:.0%} |
| Earnings buffer | — | exit {SWING_EARNINGS_BUFFER_DAYS} days before earnings |
| Re-score interval | every {POSITION_RESCORE_INTERVAL} days | every {SWING_RESCORE_INTERVAL_DAYS} trading day(s) |
| Min score to hold | {POSITION_MIN_SCORE_HOLD} | {SWING_MIN_SCORE_HOLD} |

**Position stream weights:** {", ".join(f"{k} {v:.0%}" for k, v in POSITION_WEIGHTS.items())}

**Swing stream weights:** {", ".join(f"{k} {v:.0%}" for k, v in SWING_WEIGHTS.items())}

*(These numbers come straight from `config/settings.py` — if you tune them there, this page updates too.)*

---

### The pipeline, end to end

1. **Ingestion** — pulls price history, fundamentals, news, Stocktwits sentiment, insider trades,
   and options flow for every ticker on your watchlist ({len(WATCHLIST)} tickers configured,
   capped at {MAX_TICKERS_PER_RUN} per run to control API cost). Falls back to deterministic
   mock data for any source you haven't set up an API key for.
2. **Scoring** — five Claude agents (fundamentals, technical, sentiment, macro, thesis-decay)
   score each ticker from structured JSON data. Sub-scores combine into a composite per stream,
   after risk filters (liquidity, short interest, earnings proximity).
3. **Your decision** — anything that clears the gate shows up in the **New Plays** tab. You
   decide whether to actually take the trade in your brokerage. If you do, record it in the
   **Open Positions** tab's "Record a new position" form.
4. **Exit tracking** — open positions are checked against stop loss, profit targets, time
   stops, trailing stops, and an earnings blackout window, and periodically re-scored to catch
   thesis decay.
5. **Reporting** — win rate, expectancy, and signal attribution (which sub-scores actually
   correlate with wins) roll up in the **Performance** and **Attribution** tabs, and in the
   Excel report (`outputs/reports/`).

### How to use this dashboard

- **Overview** — at-a-glance counts and whether weight recalibration is due for either stream.
- **New Plays** — tickers that cleared the gate on the most recent scoring run.
- **Open Positions** — your tracked positions with live unrealized P&L (refresh via the
  "Refresh Prices" button), plus the form to record a new one when you take a trade.
- **Exit Log** — exits triggered in the last 7 days (stop/target/time/trailing/earnings/thesis).
- **Performance** / **Attribution** — win rate, expectancy, and which signals correlate with wins.
- **Weights** — when each stream's scoring weights were last recalibrated, and whether a review
  is due.
- **"Run Full Pipeline"** button (top left) — runs ingestion + scoring + exit-checking + report
  generation in one go. This calls Claude for every ticker on your watchlist, which **costs real
  API money** each time you click it — that's why there's no confirmation dialog here (clicking
  it in a dashboard you launched yourself *is* the confirmation).
- **"Refresh Prices"** button — just re-fetches current quotes for open positions, no Claude
  calls, free.

### Running it outside the dashboard

```bash
source venv/bin/activate
python run.py            # prompts for confirmation before spending on Claude calls
python run.py --yes      # skips the prompt
python report.py         # generates just the Excel report from current DB state
pytest tests/ -v         # run the test suite
```

### API keys

Copy `.env.example` to `.env` and fill in:
- **`ANTHROPIC_API_KEY`** (required) — [console.anthropic.com](https://console.anthropic.com)
- `FMP_API_KEY` (recommended — real data instead
  of mock fallback)
- `NEWS_API_KEY`, `UNUSUAL_WHALES_API_KEY` (optional)

`.env` is gitignored and never committed.
""")
