"""
research.py
───────────
Run the tool-using research agent on one ticker and print a cited memo.

Usage:
    python research.py NVDA
    python research.py NVDA --model claude-sonnet-5-5 --max-tool-calls 5
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import CLAUDE_MODEL, RESEARCH_MAX_TOOL_CALLS
from src.utils.database import init_db
from src.utils.logger import setup_logger

logger = setup_logger("research")


def main() -> None:
    """Run one research job and print the memo."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ticker")
    ap.add_argument("--model", default=CLAUDE_MODEL)
    ap.add_argument("--max-tool-calls", type=int, default=RESEARCH_MAX_TOOL_CALLS)
    args = ap.parse_args()

    init_db()
    from src.agents.research_agent import memo_to_markdown, run_research
    result = run_research(args.ticker, model=args.model, max_tool_calls=args.max_tool_calls)
    print(memo_to_markdown(result))


if __name__ == "__main__":
    main()
