"""
src/evals/runner.py
────────────────────
Runs the technical agent over a frozen eval set for one or more models and
grades every output with deterministic checks.

Per model it reports:
  validity        — share of calls that returned schema-valid JSON
  grounding       — share of rationales whose cited numbers all trace to the input
  rubric MAE      — mean |LLM sub-score − deterministic rubric sub-score|
  gate agreement  — share of items where LLM and rubric agree on pass/fail
  consistency     — score std-dev and gate-flip rate across repeated identical calls
  IC              — rank correlation of score with the realised trade return
                    (small n: directional only — the backtest is the real test)
  cost / latency  — measured per call

A hard dollar budget stops the run before it overspends.
"""

import json
import logging
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config.settings import (
    BACKTEST_MAX_COST_USD,
    CLAUDE_EFFORT,
    EVAL_CONSISTENCY_REPEATS,
    EVAL_GROUNDING_TOLERANCE,
    EVAL_MODELS,
    EVAL_RESULTS_DIR,
    SWING_SCORE_GATE,
)
from src.agents import technical_agent
from src.backtest.features import ANON_TICKER
from src.backtest.metrics import information_coefficient
from src.backtest.runner import estimate_llm_cost
from src.evals.checks import consistency, grounding_check, rubric_agreement
from src.evals.dataset import DEFAULT_DATASET, load_dataset

logger = logging.getLogger(__name__)


def estimate_eval_cost(n_items: int, n_consistency: int, repeats: int, models: list[str], effort: str) -> float:
    """Upper-end dollar estimate for a full eval run."""
    calls = n_items + n_consistency * max(0, repeats - 1)
    return round(sum(estimate_llm_cost(calls, m, effort, batch=False) for m in models), 2)


def _p50(xs: list[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 1) if xs else None


def evaluate_model(
    model: str,
    items: list[dict[str, Any]],
    effort: str = CLAUDE_EFFORT,
    repeats: int = EVAL_CONSISTENCY_REPEATS,
    n_consistency: int = 10,
    budget: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """
    Grade one model on `items`. `budget` is a shared {'spent', 'max'} dict so a
    multi-model run stops as a whole once the cap is reached.
    """
    budget = budget if budget is not None else {"spent": 0.0, "max": BACKTEST_MAX_COST_USD}
    rows: list[dict[str, Any]] = []
    costs, latencies = [], []
    stopped_early = False

    def _call(item: dict, cached: bool) -> Optional[dict]:
        nonlocal stopped_early
        if budget["spent"] >= budget["max"]:
            stopped_early = True
            return None
        out = technical_agent.score_technical(
            ANON_TICKER, item["input"], model=model, context="eval",
            effort=effort, use_cache=cached,
        )
        if out is not None:
            budget["spent"] += out.get("cost_usd", 0.0) or 0.0
            costs.append(out.get("original_cost_usd") or 0.0)
            latencies.append(out.get("original_latency_ms"))
        return out

    for i, item in enumerate(items):
        first = _call(item, cached=True)
        scores = [first["score"] if first else None]
        if i < n_consistency:
            for _ in range(repeats - 1):
                again = _call(item, cached=False)
                scores.append(again["score"] if again else None)

        row: dict[str, Any] = {
            "id": item["id"],
            "valid": first is not None,
            "score": first["score"] if first else None,
            "rules_score": item["rules_score"],
            "forward_return": item["forward_return"],
        }
        if first is not None:
            g = grounding_check(first.get("rationale", ""), item["input"], EVAL_GROUNDING_TOLERANCE)
            r = rubric_agreement(first.get("breakdown"), item["rules_breakdown"])
            row.update({
                "grounded": g["grounded"],
                "ungrounded_numbers": g["ungrounded"],
                "numbers_cited": g["numbers_cited"],
                "rubric_mae": r["mae"],
                "gate_agrees_with_rules": (first["score"] >= SWING_SCORE_GATE) == (item["rules_score"] >= SWING_SCORE_GATE),
                "rationale": first.get("rationale"),
            })
        if i < n_consistency:
            row["consistency"] = consistency(scores, SWING_SCORE_GATE)
        rows.append(row)

    df = pd.DataFrame(rows)
    valid = df[df["valid"]] if not df.empty else df
    cons = [r["consistency"] for r in rows if r.get("consistency") and r["consistency"]["std"] is not None]

    def _mean(col: str) -> Optional[float]:
        if valid.empty or col not in valid:
            return None
        s = valid[col].dropna().astype(float)
        return round(float(s.mean()), 4) if len(s) else None

    return {
        "model": model,
        "effort": effort,
        "n_items": len(items),
        "stopped_early_budget": stopped_early,
        "validity_rate": round(float(df["valid"].mean()), 4) if not df.empty else None,
        "grounded_rate": _mean("grounded"),
        "rubric_mae": _mean("rubric_mae"),
        "gate_agreement_with_rules": _mean("gate_agrees_with_rules"),
        "consistency_mean_std": round(statistics.fmean(c["std"] for c in cons), 4) if cons else None,
        "consistency_gate_flip_rate": round(statistics.fmean(c["gate_flip"] for c in cons), 4) if cons else None,
        "ic_vs_forward_return": information_coefficient(valid["score"], valid["forward_return"]) if not valid.empty else None,
        "cost_per_call_usd": round(statistics.fmean(costs), 6) if costs else None,
        "cost_per_1k_calls_usd": round(statistics.fmean(costs) * 1000, 2) if costs else None,
        "latency_p50_ms": _p50(latencies),
        "items": rows,
    }


def run_evals(
    models: Optional[list[str]] = None,
    dataset: str = DEFAULT_DATASET,
    effort: str = CLAUDE_EFFORT,
    repeats: int = EVAL_CONSISTENCY_REPEATS,
    n_consistency: int = 10,
    max_items: Optional[int] = None,
    max_cost_usd: float = BACKTEST_MAX_COST_USD,
    output_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Evaluate every model in `models` on the dataset; write results.json + report.md."""
    models = models or EVAL_MODELS
    items = load_dataset(dataset)[: max_items or None]
    budget = {"spent": 0.0, "max": max_cost_usd}
    per_model = [evaluate_model(m, items, effort, repeats, n_consistency, budget) for m in models]

    # Rules baseline IC on the same items, for reference
    df = pd.DataFrame(items)
    results = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset,
        "n_items": len(items),
        "effort": effort,
        "repeats": repeats,
        "n_consistency_items": min(n_consistency, len(items)),
        "rules_ic_vs_forward_return": information_coefficient(df["rules_score"], df["forward_return"]),
        "spent_usd": round(budget["spent"], 4),
        "models": per_model,
    }
    run_dir = output_dir or Path(EVAL_RESULTS_DIR) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    (run_dir / "report.md").write_text(render_eval_markdown(results))
    (Path(EVAL_RESULTS_DIR) / "LATEST").write_text(run_dir.name)
    results["artifacts_dir"] = str(run_dir)
    return results


def _fmt(v: Any, pct: bool = False, digits: int = 3) -> str:
    if v is None:
        return "—"
    if pct:
        return f"{v * 100:.1f}%"
    return f"{v:.{digits}f}" if isinstance(v, float) else str(v)


def render_eval_markdown(results: dict[str, Any]) -> str:
    """Model comparison table plus the worst grounding failures as examples."""
    lines = [
        "# Technical agent — eval report",
        "",
        f"Dataset `{results['dataset']}` · {results['n_items']} items · effort `{results['effort']}` · "
        f"consistency: {results['n_consistency_items']} items × {results['repeats']} runs · "
        f"spent ${results['spent_usd']:.4f}",
        "",
        "| Model | Valid JSON | Grounded rationale | Rubric MAE | Gate agrees w/ rules | Score std (repeat) | "
        "Gate flips (repeat) | IC (n small) | $ / 1k calls | p50 latency |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in results["models"]:
        ic = (m.get("ic_vs_forward_return") or {}).get("ic")
        lines.append(
            f"| `{m['model']}` | {_fmt(m['validity_rate'], True)} | {_fmt(m['grounded_rate'], True)} | "
            f"{_fmt(m['rubric_mae'])} | {_fmt(m['gate_agreement_with_rules'], True)} | "
            f"{_fmt(m['consistency_mean_std'])} | {_fmt(m['consistency_gate_flip_rate'], True)} | "
            f"{_fmt(ic)} | {_fmt(m['cost_per_1k_calls_usd'], digits=2)} | "
            f"{_fmt(m['latency_p50_ms'], digits=0)} ms |"
        )
    rules_ic = (results.get("rules_ic_vs_forward_return") or {}).get("ic")
    lines += ["", f"Rules baseline IC on the same items: {_fmt(rules_ic)}.", ""]

    examples = [
        (m["model"], it) for m in results["models"] for it in m["items"]
        if it.get("ungrounded_numbers")
    ][:6]
    if examples:
        lines += ["## Ungrounded numbers (examples)", ""]
        for model, it in examples:
            lines.append(f"- `{model}` · {it['id']}: cited {it['ungrounded_numbers']} — “{(it.get('rationale') or '')[:220]}”")
        lines.append("")
    lines += [
        "## Method",
        "",
        "- Inputs are real point-in-time technicals from the backtest's out-of-sample window, anonymised.",
        "- All graders are deterministic code (no LLM-as-judge).",
        "- *Grounded*: every number in the rationale matches an input value (±2%) or a rubric constant.",
        "- *Rubric MAE*: distance from the rubric applied mechanically — low means the model follows "
        "the written rubric; it is not a measure of predictive quality.",
        "- *Gate flips*: share of repeated identical calls where the pass/fail decision changed.",
        "",
    ]
    return "\n".join(lines)


def regrade(results: dict[str, Any], dataset: Optional[str] = None) -> dict[str, Any]:
    """
    Re-run the deterministic grounding grader over stored rationales — no API calls.
    Used after a grader fix so old runs are scored by the current grader.
    """
    items = {i["id"]: i for i in load_dataset(dataset or results["dataset"])}
    for m in results["models"]:
        graded = []
        for it in m["items"]:
            if not it.get("valid"):
                continue
            g = grounding_check(it.get("rationale") or "", items[it["id"]]["input"], EVAL_GROUNDING_TOLERANCE)
            it.update({"grounded": g["grounded"], "ungrounded_numbers": g["ungrounded"],
                       "numbers_cited": g["numbers_cited"]})
            graded.append(g["grounded"])
        m["grounded_rate"] = round(sum(graded) / len(graded), 4) if graded else None
    results["regraded_at"] = datetime.now().isoformat(timespec="seconds")
    return results


def load_latest_results() -> Optional[dict[str, Any]]:
    """Return the most recent eval run (used by the dashboard), or None."""
    pointer = Path(EVAL_RESULTS_DIR) / "LATEST"
    if not pointer.exists():
        return None
    path = Path(EVAL_RESULTS_DIR) / Path(pointer.read_text().strip()).name / "results.json"
    return json.loads(path.read_text()) if path.exists() else None
