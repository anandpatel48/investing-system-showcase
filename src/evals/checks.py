"""
src/evals/checks.py
────────────────────
Deterministic graders for agent outputs. No LLM-as-judge: every check here
is code, so the eval itself can't hallucinate and is cheap to rerun.

  grounding_check   — every number cited in the rationale must appear in the
                      input data (or be a rubric constant). Catches invented
                      figures, the most damaging failure for a financial agent.
  rubric_agreement  — distance between the LLM's sub-scores and the
                      deterministic rubric applied to the same input.
  consistency       — spread of scores when the identical input is re-run.
"""

import math
import re
import statistics
from typing import Any, Iterable, Optional

# Numbers that legitimately appear in a rationale because the rubric defines them
RUBRIC_CONSTANTS = {0, 1, 1.0, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 20, 26, 40, 50, 65, 75, 100, 200}

_NUM_RE = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:,\d{3})*(?:\.\d+)?")


_RANGE_RE = re.compile(r"(\d)\s*[-–]\s*(\d)")


def extract_numbers(text: str) -> list[float]:
    """
    Return every numeric literal in `text` (commas stripped, % and × ignored).

    Ranges like "40-50" are read as 40 and 50, not 40 and -50.
    """
    if not text:
        return []
    text = _RANGE_RE.sub(r"\1 to \2", text)
    out = []
    for m in _NUM_RE.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return out


def _flatten_numbers(data: Any) -> list[float]:
    """All numeric leaf values in a nested dict/list."""
    if isinstance(data, bool):
        return []
    if isinstance(data, (int, float)):
        return [float(data)] if not math.isnan(float(data)) else []
    if isinstance(data, dict):
        return [x for v in data.values() for x in _flatten_numbers(v)]
    if isinstance(data, (list, tuple)):
        return [x for v in data for x in _flatten_numbers(v)]
    return []


def _matches(value: float, candidates: Iterable[float], rel_tol: float) -> bool:
    for c in candidates:
        # Allow sign-stripped citations ("down 3.2%" for -3.2) and rounding to the shown precision
        for target in (c, abs(c)):
            if math.isclose(value, target, rel_tol=rel_tol, abs_tol=0.051):
                return True
    return False


def grounding_check(rationale: str, input_data: dict, rel_tol: float = 0.02) -> dict[str, Any]:
    """
    Check that numbers cited in `rationale` come from `input_data`.

    Returns {numbers_cited, ungrounded, grounded} where grounded is True when
    nothing ungrounded was found. Rubric constants (e.g. "RSI above 50") are allowed.
    """
    cited = extract_numbers(rationale or "")
    pool = _flatten_numbers(input_data)
    ungrounded = [
        n for n in cited
        if n not in RUBRIC_CONSTANTS and not _matches(n, pool, rel_tol)
    ]
    return {"numbers_cited": len(cited), "ungrounded": ungrounded, "grounded": not ungrounded}


def rubric_agreement(llm_breakdown: Optional[dict], rules_breakdown: dict) -> dict[str, Any]:
    """Mean absolute difference between LLM and rubric sub-scores (0-10 scale)."""
    if not llm_breakdown:
        return {"mae": None, "per_component": {}}
    diffs = {}
    for k, rv in rules_breakdown.items():
        lv = llm_breakdown.get(k)
        if lv is not None and rv is not None:
            diffs[k] = round(abs(float(lv) - float(rv)), 3)
    mae = round(statistics.fmean(diffs.values()), 3) if diffs else None
    return {"mae": mae, "per_component": diffs}


def consistency(scores: list[Optional[float]], gate: float) -> dict[str, Any]:
    """
    Spread of repeated scores for one input: standard deviation, range, and
    whether the gate decision flipped between runs (the costly kind of noise).
    """
    s = [float(x) for x in scores if x is not None]
    if len(s) < 2:
        return {"n": len(s), "std": None, "range": None, "gate_flip": None}
    decisions = {x >= gate for x in s}
    return {
        "n": len(s),
        "std": round(statistics.stdev(s), 4),
        "range": round(max(s) - min(s), 3),
        "gate_flip": len(decisions) > 1,
    }
