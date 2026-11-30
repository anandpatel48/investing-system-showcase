"""
run.py
──────
Run the full pipeline: ingest -> score (both streams) -> exit-check -> report.

This calls Claude for every ticker on your watchlist, which costs real API
money, so it asks for confirmation unless you pass --yes.

Usage:
    python run.py            # prompts for confirmation
    python run.py --yes      # runs immediately
"""

import argparse
import sys
from pathlib import Path

# Ensure the project root is on sys.path regardless of how this is invoked
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import MAX_TICKERS_PER_RUN, WATCHLIST, validate_config
from src.pipeline import run_pipeline
from src.utils.logger import setup_logger

logger = setup_logger("daily")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", "-y", action="store_true",
                         help="Skip the confirmation prompt")
    args = parser.parse_args()

    print("\n── Investing System — Run Everything ─────────────────────\n")

    missing = validate_config()
    if missing:
        print(f"[config] WARNING: These keys are not set in .env: {', '.join(missing)}")
        print("         Affected sources will fall back to mock data.\n")

    ticker_count = min(len(WATCHLIST), MAX_TICKERS_PER_RUN)
    print(f"[pipeline] About to ingest + score {ticker_count} ticker(s): "
          f"{', '.join(WATCHLIST[:MAX_TICKERS_PER_RUN])}")
    print("[pipeline] Each ticker makes ~5 Claude calls across both streams — "
          "actual cost depends on response length, but expect a few cents per ticker.\n")

    if not args.yes:
        answer = input("Proceed? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print("Aborted.")
            return

    summary = run_pipeline()

    print("\n── Done ───────────────────────────────────────────────────")
    print(f"Tickers scored:     {summary['tickers_run']}")
    print(f"New plays (gated):  {summary['tickers_passed']}")
    print(f"Claude calls:       {summary['claude_calls']}  (~${summary['claude_cost_usd']:.4f})")
    print(f"Exits triggered:    {summary['exits_triggered']}")
    print(f"Report written to:  {summary['report_path']}")
    if summary["errors"]:
        print(f"\n[warning] {len(summary['errors'])} error(s) occurred:")
        for err in summary["errors"]:
            print(f"  - {err}")
    print()


if __name__ == "__main__":
    main()
