"""
report.py
─────────
Generate a local Excel report of new plays, open positions, recent exits,
and performance. Run this whenever you want a fresh snapshot.

Usage:
    python report.py
"""

import sys
from pathlib import Path

# Ensure the project root is on sys.path regardless of how this is invoked
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.reporting.excel_report import generate_report
from src.utils.logger import setup_logger

logger = setup_logger("report")


def main():
    print("\n── Investing System — Report ─────────────────────────────\n")
    path = generate_report()
    print(f"[report] Wrote {path}")
    print("\nOpen it in Excel/Numbers to review new plays, open positions,")
    print("recent exits, and performance.\n")


if __name__ == "__main__":
    main()
