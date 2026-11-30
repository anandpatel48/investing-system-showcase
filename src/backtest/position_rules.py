"""
src/backtest/position_rules.py
───────────────────────────────
The fundamentals agent's written rubric, implemented as plain code — the
ablation baseline for the position-stream backtest. Same inputs, same
thresholds, no judgment. Earnings quality is omitted (no free history of
earnings surprises).

Composite weights follow the rubric's instruction to weight revenue growth
and FCF yield most heavily: growth 30%, FCF yield 30%, margins 20%, debt 20%.
"""

from typing import Any, Optional

WEIGHTS = {"revenue_growth": 0.30, "fcf_yield": 0.30, "margins": 0.20, "debt_health": 0.20}


def _growth(g: Optional[float]) -> float:
    if g is None:
        return 5.0
    if g >= 20:
        return 9.5
    if g >= 10:
        return 7.5
    if g >= 5:
        return 5.5
    if g >= 0:
        return 3.0
    return 1.5


def _margins(f: dict[str, Any]) -> float:
    chg, fcf_m = f.get("gross_margin_change_pp"), f.get("fcf_margin_pct")
    if chg is None:
        return 6.0
    if chg > 0.5:
        return 9.5 if (fcf_m or 0) > 10 else 7.5
    if chg >= -0.5:
        return 7.0
    return 3.0 if chg >= -2 else 2.0


def _fcf_yield(y: Optional[float]) -> float:
    if y is None:
        return 5.0
    if y >= 5:
        return 9.5
    if y >= 2:
        return 7.0
    if y >= 0:
        return 3.0
    return 1.0


def _debt(f: dict[str, Any]) -> float:
    if f.get("negative_equity"):
        return 3.0
    de, ndr = f.get("debt_to_equity"), f.get("net_debt_to_revenue")
    if (ndr is not None and ndr < 0) or (de is not None and de < 0.5):
        return 9.5
    if de is None:
        return 5.0
    return 7.0 if de <= 1.5 else 3.0


def position_rules_breakdown(f: dict[str, Any]) -> dict[str, float]:
    """The four rubric components for a point-in-time fundamentals dict."""
    return {
        "revenue_growth": _growth(f.get("revenue_growth_pct")),
        "fcf_yield": _fcf_yield(f.get("fcf_yield_pct")),
        "margins": _margins(f),
        "debt_health": _debt(f),
    }


def position_rules_score(f: Optional[dict[str, Any]]) -> Optional[float]:
    """Weighted 0-10 composite, or None without inputs."""
    if not f:
        return None
    b = position_rules_breakdown(f)
    return round(sum(b[k] * w for k, w in WEIGHTS.items()), 3)
