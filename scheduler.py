"""
scheduler.py
────────────
Long-running scheduler for unattended deployments (see docker-compose.yml).

Runs the full pipeline once per weekday after the US close. Times are in the
container's local timezone — set TZ=America/New_York (the compose file does).

Usage:
    python scheduler.py              # run forever
    python scheduler.py --once       # run the pipeline once now and exit
"""

import argparse
import sys
import time
from pathlib import Path

import schedule

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.utils.database import init_db
from src.utils.logger import setup_logger

logger = setup_logger("scheduler")

RUN_AT = "16:45"   # after the 16:00 ET close, once daily bars have settled


def job() -> None:
    """Run the pipeline; never let one failed run kill the scheduler."""
    from src.pipeline import run_pipeline
    try:
        summary = run_pipeline()
        logger.info("[scheduler] run complete: %s", {k: v for k, v in summary.items() if k != "errors"})
        if summary["errors"]:
            logger.warning("[scheduler] %d error(s): %s", len(summary["errors"]), summary["errors"])
    except Exception as exc:
        logger.exception("[scheduler] pipeline run failed: %s", exc)


def main() -> None:
    """Schedule weekday runs, or run once with --once."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    init_db()
    if args.once:
        job()
        return
    for day in ("monday", "tuesday", "wednesday", "thursday", "friday"):
        getattr(schedule.every(), day).at(RUN_AT).do(job)
    logger.info("[scheduler] weekday runs scheduled at %s local time", RUN_AT)
    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    main()
