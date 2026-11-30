"""
init_db.py
──────────
Run this from the project root to initialise the database and verify Phase 1.

Usage:
    python init_db.py
"""

import sys
from pathlib import Path

# Ensure the project root is on sys.path regardless of how this is invoked
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import DB_PATH, validate_config
from src.utils.database import init_db, upsert_ticker, insert_position, get_open_positions
from src.utils.logger import setup_logger
from datetime import date

logger = setup_logger("init")


def main():
    print("\n── Investing System — Phase 1 setup ──────────────────────\n")

    # 1. Config check
    missing = validate_config()
    if missing:
        print(f"[config] WARNING: These keys are not set in .env: {', '.join(missing)}")
        print("         That's OK for now — add them before running Phase 2.\n")
    else:
        print("[config] All API keys present.\n")

    # 2. Database
    print(f"[db] Initialising database at: {DB_PATH}")
    init_db()
    print("[db] Schema created successfully.\n")

    # 3. Smoke test
    print("[db] Running smoke test...")
    upsert_ticker("AAPL", "Apple Inc.", "Technology", 3_000_000_000_000)
    upsert_ticker("NVDA", "NVIDIA Corporation", "Technology", 2_500_000_000_000)

    pos_id = insert_position(
        ticker="NVDA",
        stream="position",
        entry_date=date.today().isoformat(),
        entry_price=875.00,
        stop_loss=765.00,
        target_1=1050.00,
        entry_score=7.8,
        thesis="Test position — delete me.",
        target_2=1225.00,
        entry_score_detail={
            "fundamentals": 8.2, "macro": 7.5,
            "ownership": 8.0,    "sentiment": 7.2,
        },
    )

    open_pos = get_open_positions()
    assert len(open_pos) >= 1, "Position insert failed"

    print(f"[db] Inserted test ticker + position (id={pos_id}) — OK")
    print(f"[db] Open positions: {len(open_pos)}\n")
    print("── All checks passed. Phase 1 is ready. ─────────────────\n")
    print("Next steps:")
    print("  1. Run tests:    pytest tests/test_phase1.py -v")
    print("  2. Add API keys to .env")
    print("  3. Say 'build Phase 2' in your Claude Project\n")


if __name__ == "__main__":
    main()
