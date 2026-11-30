"""
src/utils/logger.py
────────────────────
Centralised logging setup.
Call setup_logger() once from main.py; every module then just does:
    import logging
    logger = logging.getLogger(__name__)
"""

import logging
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from config.settings import LOGS_DIR


# HTTP client libraries log full request URLs / headers at DEBUG. Some data
# providers put API keys in the query string, so never let these reach the files.
_NOISY_LOGGERS = ("urllib3", "requests", "httpx", "httpcore", "anthropic", "yfinance", "peewee")


def quiet_http_loggers() -> None:
    """Cap HTTP-client loggers at WARNING so URLs carrying API keys are never written to logs."""
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def setup_logger(run_type: str = "daily", level: int = logging.INFO) -> logging.Logger:
    """
    Configure root logger with:
      - Console handler (INFO and above)
      - Rotating file handler (DEBUG and above, one file per day)
    """
    log_file = LOGS_DIR / f"{run_type}_{datetime.utcnow().strftime('%Y%m%d')}.log"

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    quiet_http_loggers()

    # Avoid adding duplicate handlers on repeated calls
    if root.handlers:
        return root

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # File
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    root.info(f"[logger] Logging to {log_file}")
    return root
