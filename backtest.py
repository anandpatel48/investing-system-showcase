"""
backtest.py
───────────
Walk-forward backtest of the swing stream's technical signal.

Usage:
    python backtest.py                                  # swing: rules baseline only (free)
    python backtest.py --stream position                # position stream (fundamentals), rules only
    python backtest.py --stream position --llm batch --model claude-haiku-5-5
    python backtest.py --llm batch                      # + LLM scoring via Batch API (50% off)
    python backtest.py --llm sync --model claude-haiku-5-5 --max-cost 2
    python backtest.py --tickers AAPL NVDA --oos-start 2026-08-01

LLM modes ask for confirmation with a cost estimate unless --yes is passed.
Identical requests are served from the local cache, so reruns cost nothing.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import (
    BACKTEST_IS_START,
    BACKTEST_MAX_COST_USD,
    BACKTEST_OOS_START,
    CLAUDE_EFFORT,
    CLAUDE_MODEL,
    WATCHLIST,
)
from src.utils.database import init_db
from src.utils.logger import setup_logger

logger = setup_logger("backtest")


def main() -> None:
    """Parse arguments, confirm spend, run the backtest and print the headline table."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream", choices=["swing", "position"], default="swing")
    ap.add_argument("--llm", choices=["none", "sync", "batch"], default="none")
    ap.add_argument("--model", default=CLAUDE_MODEL)
    ap.add_argument("--effort", default=CLAUDE_EFFORT)
    ap.add_argument("--tickers", nargs="+", default=None)
    ap.add_argument("--is-start", default=None)
    ap.add_argument("--oos-start", default=BACKTEST_OOS_START)
    ap.add_argument("--end", default=None)
    ap.add_argument("--max-cost", type=float, default=BACKTEST_MAX_COST_USD)
    ap.add_argument("--yes", "-y", action="store_true")
    args = ap.parse_args()

    init_db()
    if args.stream == "position":
        run_position(args)
        return
    args.tickers = args.tickers or WATCHLIST
    args.is_start = args.is_start or BACKTEST_IS_START
    from src.backtest import runner
    from src.backtest.report import render_markdown

    if args.llm != "none":
        from datetime import date
        from src.backtest.data import load_universe
        from datetime import timedelta
        hist = load_universe(args.tickers, date.fromisoformat(args.is_start) - timedelta(days=480))
        n = len(runner.build_decisions(hist, date.fromisoformat(args.oos_start)))
        est = runner.estimate_llm_cost(n, args.model, args.effort, batch=args.llm == "batch")
        print(f"\n[backtest] {n} out-of-sample decisions to score with {args.model} "
              f"(effort={args.effort}, mode={args.llm}).")
        print(f"[backtest] Estimated cost ≤ ${est:.2f} before local-cache hits "
              f"(hard cap ${args.max_cost:.2f}).\n")
        if not args.yes and input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Aborted.")
            return

    summary = runner.run_backtest(
        tickers=args.tickers, llm_mode=args.llm, model=args.model, effort=args.effort,
        max_cost_usd=args.max_cost, is_start=args.is_start, oos_start=args.oos_start, end=args.end,
    )
    print(render_markdown(summary).split("## How to read this")[0])
    print(f"Artifacts: {summary['artifacts_dir']}")


def run_position(args: argparse.Namespace) -> None:
    """Position-stream backtest: estimate, confirm (if LLM), run, print."""
    from datetime import date
    from src.backtest import position_runner as pr
    from config.settings import POSITION_BACKTEST_START

    start = args.is_start or POSITION_BACKTEST_START
    if args.llm != "none":
        from datetime import timedelta
        from src.backtest.data import load_history, load_universe
        from src.backtest.fundamentals_data import load_universe_fundamentals
        from config.settings import BACKTEST_BENCHMARK, POSITION_BACKTEST_UNIVERSE
        tickers = args.tickers or POSITION_BACKTEST_UNIVERSE
        fund = load_universe_fundamentals(tickers)
        ls = date.fromisoformat(start) - timedelta(days=30)
        dec = pr.build_position_decisions(load_universe(list(fund), ls), fund,
                                          load_history(BACKTEST_BENCHMARK, ls), date.fromisoformat(args.oos_start))
        est = pr.estimate_position_llm_cost(len(dec), args.model, batch=args.llm == "batch")
        print(f"\n[backtest] {len(dec)} out-of-sample position decisions to score with {args.model} "
              f"({args.llm}). Estimated cost ≤ ${est:.2f} (hard cap ${args.max_cost:.2f}).\n")
        if not args.yes and input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Aborted.")
            return
    s = pr.run_position_backtest(tickers=args.tickers, llm_mode=args.llm, model=args.model, effort=args.effort,
                                 max_cost_usd=args.max_cost, start=start, oos_start=args.oos_start, end=args.end)
    print(pr.render_position_markdown(s).split("## How to read this")[0])
    print(f"Artifacts: {s['artifacts_dir']}")


if __name__ == "__main__":
    main()
