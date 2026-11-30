"""
src/reporting/excel_report.py
──────────────────────────────
Builds a local multi-sheet Excel workbook summarizing new plays, open
positions, recent exits, and performance — read straight from the DB via
src/utils/database.py and src/exits/performance.py. No email, no network
delivery: this writes a file to disk for the user to open themselves.
"""

import logging
import sys
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.settings import REPORTS_DIR
from src.data.price_collector import get_current_quote
from src.exits.performance import (
    get_attribution_report,
    get_performance_summary,
    is_weight_recalibration_due,
)
from src.utils.database import (
    get_latest_weight_change,
    get_open_positions,
    get_recent_exit_log,
    get_recent_passed_scores,
)

logger = logging.getLogger(__name__)

STREAMS = ["position", "swing"]

# Column name -> openpyxl number_format. Values in these columns must already
# be stored as fractions (e.g. 0.053, not 5.3) so Excel's "%" format doesn't
# double-multiply.
PERCENT_COLS = {
    "unrealized_pnl_pct", "pct_to_stop", "pct_to_target_1",
    "win_rate", "avg_win_pnl", "avg_loss_pnl", "expectancy",
}
CURRENCY_COLS = {
    "entry_price", "current_price", "stop_loss", "target_1", "target_2",
    "price_at_trigger",
}
HEADER_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
HEADER_FONT = Font(bold=True)
GREEN_FONT = Font(color="1E7B34")
RED_FONT = Font(color="B00020")


def _rows_to_df(rows: list, placeholder_col: str, empty_message: str) -> pd.DataFrame:
    """Convert sqlite3.Row objects to a DataFrame; write a placeholder row if empty."""
    if not rows:
        return pd.DataFrame([{placeholder_col: empty_message}])
    return pd.DataFrame([dict(r) for r in rows])


def _new_plays_df(rows: list) -> pd.DataFrame:
    """Scores that cleared the gate, one row per ticker/stream."""
    cols = ["ticker", "stream", "run_date", "composite_score",
            "fundamentals_score", "macro_score", "ownership_score",
            "technical_score", "volume_options_score", "catalyst_score",
            "sentiment_score", "risk_filter_passed", "risk_filter_reason"]
    df = _rows_to_df(rows, "ticker", "No new plays cleared the gate in this window")
    return df[[c for c in cols if c in df.columns]]


def _open_positions_df(rows: list) -> pd.DataFrame:
    """Open positions enriched with a live quote for unrealized P&L."""
    if not rows:
        return pd.DataFrame([{"ticker": "No open positions"}])

    today = date.today()
    out = []
    for p in rows:
        row = dict(p)
        entry_price = row["entry_price"]
        entry_date = date.fromisoformat(row["entry_date"])
        current_price = None
        try:
            quote = get_current_quote(row["ticker"])
            current_price = quote.get("price")
        except Exception as exc:
            logger.warning("[report] %s: quote lookup failed (%s) — leaving blank", row["ticker"], exc)

        row["current_price"] = current_price
        row["days_held"] = (today - entry_date).days
        if current_price:
            row["unrealized_pnl_pct"] = (current_price - entry_price) / entry_price
            row["pct_to_stop"] = (current_price - row["stop_loss"]) / current_price
            row["pct_to_target_1"] = (row["target_1"] - current_price) / current_price
        else:
            row["unrealized_pnl_pct"] = None
            row["pct_to_stop"] = None
            row["pct_to_target_1"] = None
        out.append(row)

    cols = ["ticker", "stream", "entry_date", "entry_price", "current_price",
            "unrealized_pnl_pct", "days_held", "stop_loss", "target_1", "target_2",
            "pct_to_stop", "pct_to_target_1", "shares", "thesis"]
    df = pd.DataFrame(out)
    return df[[c for c in cols if c in df.columns]]


def _exit_log_df(rows: list, lookback_days: int) -> pd.DataFrame:
    cols = ["trigger_date", "ticker", "trigger_type", "trigger_name",
            "action_taken", "price_at_trigger", "detail"]
    df = _rows_to_df(rows, "ticker", f"No exits triggered in the last {lookback_days} days")
    return df[[c for c in cols if c in df.columns]]


def _performance_df() -> pd.DataFrame:
    rows = []
    for stream in [None, *STREAMS]:
        summary = get_performance_summary(stream=stream)
        summary["stream"] = stream or "combined"
        # avg_win_pnl / avg_loss_pnl / expectancy come from outcomes.pnl_pct,
        # which is stored as percentage points (5.3 == 5.3%) — normalize to a
        # fraction so Excel's "0.0%" format doesn't multiply by 100 twice.
        for key in ("avg_win_pnl", "avg_loss_pnl", "expectancy"):
            if summary.get(key) is not None:
                summary[key] = summary[key] / 100
        rows.append(summary)
    df = pd.DataFrame(rows)
    cols = ["stream", "total", "win", "loss", "breakeven", "win_rate",
            "avg_win_pnl", "avg_loss_pnl", "expectancy", "expectancy_min_trades"]
    return df[[c for c in cols if c in df.columns]]


def _attribution_df() -> pd.DataFrame:
    rows = []
    for stream in STREAMS:
        report = get_attribution_report(stream=stream)
        for outcome, sub_scores in report.items():
            rows.append({"stream": stream, "outcome": outcome, **sub_scores})
    if not rows:
        return pd.DataFrame([{"stream": "No closed trades yet"}])
    return pd.DataFrame(rows)


def _weights_df() -> pd.DataFrame:
    rows = []
    for stream in STREAMS:
        last_change = get_latest_weight_change(stream)
        row = dict(last_change) if last_change else {}
        row["stream"] = stream
        row["is_recal_due"] = is_weight_recalibration_due(stream)
        rows.append(row)
    return pd.DataFrame(rows)


def _summary_df(new_play_count: int, open_position_count: int, exit_count: int,
                weights: pd.DataFrame, as_of: date) -> pd.DataFrame:
    rows = [
        {"metric": "Report date", "value": as_of.isoformat()},
        {"metric": "New plays (gated)", "value": new_play_count},
        {"metric": "Open positions", "value": open_position_count},
        {"metric": "Exits triggered", "value": exit_count},
    ]
    for _, w in weights.iterrows():
        rows.append({
            "metric": f"Weight recalibration due ({w['stream']})",
            "value": bool(w.get("is_recal_due")),
        })
    return pd.DataFrame(rows)


def _autosize_and_format(worksheet, df: pd.DataFrame) -> None:
    """Bold header, freeze row 1, size columns, apply percent/currency formats."""
    for col_idx, col_name in enumerate(df.columns, start=1):
        letter = get_column_letter(col_idx)
        header_cell = worksheet[f"{letter}1"]
        header_cell.font = HEADER_FONT
        header_cell.fill = HEADER_FILL
        header_cell.alignment = Alignment(horizontal="center")

        max_len = max([len(str(col_name))] + [len(str(v)) for v in df[col_name].head(200)])
        worksheet.column_dimensions[letter].width = min(max(max_len + 2, 10), 40)

        number_format = None
        if col_name in PERCENT_COLS:
            number_format = "0.0%"
        elif col_name in CURRENCY_COLS:
            number_format = "$#,##0.00"

        if number_format:
            for row_idx in range(2, len(df) + 2):
                worksheet[f"{letter}{row_idx}"].number_format = number_format

        if col_name == "unrealized_pnl_pct":
            for row_idx in range(2, len(df) + 2):
                cell = worksheet[f"{letter}{row_idx}"]
                if isinstance(cell.value, (int, float)):
                    cell.font = GREEN_FONT if cell.value > 0 else RED_FONT if cell.value < 0 else Font()

    worksheet.freeze_panes = "A2"


def generate_report(as_of_date: Optional[date] = None, output_dir: Optional[Path] = None,
                     exit_log_lookback_days: int = 7) -> Path:
    """
    Build the Excel workbook and write it to disk.

    Sheets: Summary, New Plays, Open Positions, Exit Log, Performance,
    Attribution, Weights. Returns the path to the written file.
    """
    as_of_date = as_of_date or date.today()
    output_dir = Path(output_dir) if output_dir else REPORTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"investing_report_{as_of_date.strftime('%Y%m%d')}.xlsx"

    new_play_rows = get_recent_passed_scores()
    position_rows = get_open_positions()
    exit_rows = get_recent_exit_log(lookback_days=exit_log_lookback_days)

    new_plays = _new_plays_df(new_play_rows)
    open_positions = _open_positions_df(position_rows)
    exit_log = _exit_log_df(exit_rows, exit_log_lookback_days)
    performance = _performance_df()
    attribution = _attribution_df()
    weights = _weights_df()
    summary = _summary_df(len(new_play_rows), len(position_rows), len(exit_rows),
                           weights, as_of_date)

    sheets = {
        "Summary": summary,
        "New Plays": new_plays,
        "Open Positions": open_positions,
        "Exit Log": exit_log,
        "Performance": performance,
        "Attribution": attribution,
        "Weights": weights,
    }

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            _autosize_and_format(writer.sheets[sheet_name], df)

    logger.info("[report] Wrote %s", path)
    return path
