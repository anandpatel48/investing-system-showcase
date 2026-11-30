"""
src/evals/dataset.py
─────────────────────
Builds a frozen eval set for the technical agent from real, point-in-time
market data (the backtest's out-of-sample decisions).

Items are sampled stratified across rules-score buckets so the set covers
weak, borderline and strong setups rather than mostly-average ones. The set
is written to evals/datasets/ as JSONL and checked in, so every model and
every prompt change is graded on the exact same inputs.
"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.settings import BACKTEST_OOS_START, EVAL_DATASETS_DIR, WATCHLIST
from src.backtest.rules import rules_breakdown, rules_score

DEFAULT_DATASET = "technical_v1"


def dataset_path(name: str = DEFAULT_DATASET) -> Path:
    return Path(EVAL_DATASETS_DIR) / f"{name}.jsonl"


def build_technical_dataset(
    n_items: int = 40,
    name: str = DEFAULT_DATASET,
    tickers: Optional[list[str]] = None,
    start: str = BACKTEST_OOS_START,
    seed: int = 11,
    decisions: Optional[pd.DataFrame] = None,
) -> Path:
    """
    Sample `n_items` decisions (stratified by rules score) and write them as JSONL.

    Each line: id, input (anonymised agent input), rules_breakdown, rules_score,
    forward_return (the simulated trade's net return — used only for IC, never
    shown to the model).
    """
    if decisions is None:
        from src.backtest.data import load_universe
        from src.backtest.runner import build_decisions
        hist = load_universe(tickers or WATCHLIST, date.fromisoformat(start) - timedelta(days=480))
        decisions = build_decisions(hist, date.fromisoformat(start))
    if decisions.empty:
        raise RuntimeError("no decisions available to sample from")

    df = decisions.copy()
    df["bucket"] = pd.cut(df["rules_score"], bins=[0, 4, 5.5, 6.5, 7.5, 10.01], right=False)
    per_bucket = max(1, n_items // df["bucket"].nunique())
    sample = (
        df.groupby("bucket", observed=True, group_keys=False)
          .apply(lambda g: g.sample(min(len(g), per_bucket), random_state=seed))
    )
    if len(sample) < n_items:
        rest = df.drop(sample.index)
        sample = pd.concat([sample, rest.sample(min(len(rest), n_items - len(sample)), random_state=seed)])
    sample = sample.sort_values(["decision_date", "ticker"]).head(n_items)

    path = dataset_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for i, (_, row) in enumerate(sample.iterrows()):
            inp = json.loads(row["agent_input"])
            f.write(json.dumps({
                "id": f"{name}-{i:03d}",
                "input": inp,
                "rules_breakdown": rules_breakdown(inp),
                "rules_score": rules_score(inp),
                "forward_return": float(row["return_pct"]),
            }, sort_keys=True) + "\n")
    return path


def load_dataset(name: str = DEFAULT_DATASET) -> list[dict[str, Any]]:
    """Read a frozen eval set."""
    path = dataset_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run `python evals.py build-dataset` first")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
