"""
evals.py
────────
Eval suite for the technical agent.

Usage:
    python evals.py build-dataset                 # freeze an eval set from real OOS data (free)
    python evals.py run                           # compare EVAL_MODELS (asks first: spends API $)
    python evals.py run --models claude-haiku-5-5 --items 20 --repeats 3 --max-cost 1
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import (
    BACKTEST_MAX_COST_USD,
    CLAUDE_EFFORT,
    EVAL_CONSISTENCY_REPEATS,
    EVAL_MODELS,
)
from src.utils.database import init_db
from src.utils.logger import setup_logger

logger = setup_logger("evals")


def main() -> None:
    """Dispatch build-dataset / run subcommands."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-dataset")
    b.add_argument("--items", type=int, default=40)
    b.add_argument("--name", default="technical_v1")

    r = sub.add_parser("run")
    r.add_argument("--models", nargs="+", default=EVAL_MODELS)
    r.add_argument("--dataset", default="technical_v1")
    r.add_argument("--effort", default=CLAUDE_EFFORT)
    r.add_argument("--items", type=int, default=None)
    r.add_argument("--repeats", type=int, default=EVAL_CONSISTENCY_REPEATS)
    r.add_argument("--consistency-items", type=int, default=10)
    r.add_argument("--max-cost", type=float, default=BACKTEST_MAX_COST_USD)
    r.add_argument("--yes", "-y", action="store_true")
    args = ap.parse_args()

    init_db()
    if args.cmd == "build-dataset":
        from src.evals.dataset import build_technical_dataset
        path = build_technical_dataset(n_items=args.items, name=args.name)
        print(f"Wrote {path}")
        return

    from src.evals.dataset import load_dataset
    from src.evals.runner import estimate_eval_cost, render_eval_markdown, run_evals
    n = len(load_dataset(args.dataset)[: args.items or None])
    est = estimate_eval_cost(n, min(args.consistency_items, n), args.repeats, args.models, args.effort)
    print(f"\n[evals] {n} items × {len(args.models)} model(s), consistency "
          f"{min(args.consistency_items, n)} items × {args.repeats} runs.")
    print(f"[evals] Estimated cost ≤ ${est:.2f} before cache hits (hard cap ${args.max_cost:.2f}).\n")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Aborted.")
        return
    results = run_evals(
        models=args.models, dataset=args.dataset, effort=args.effort, repeats=args.repeats,
        n_consistency=args.consistency_items, max_items=args.items, max_cost_usd=args.max_cost,
    )
    print(render_eval_markdown(results).split("## Method")[0])
    print(f"Artifacts: {results['artifacts_dir']}")


if __name__ == "__main__":
    main()
