"""
src/backtest/metrics.py
────────────────────────
Performance statistics for backtested strategies.

The headline question is not "did it make money" — in a rising market almost
anything long does — but "did the signal pick better trades than chance?"
random_entry_baseline() answers that: it draws the same number of trades at
random from the same candidate pool, with the same exit rules, many times.
"""

import math
from typing import Optional

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def trade_stats(returns: pd.Series, bars_held: Optional[pd.Series] = None) -> dict:
    """
    Summary stats for a set of per-trade returns (fractions).

    sharpe_annualised assumes trades are taken back-to-back at the average
    holding period, so it is an approximation — reported alongside per-trade
    Sharpe so the assumption is visible.
    """
    r = pd.Series(returns, dtype=float).dropna()
    n = int(len(r))
    if n == 0:
        return {"n_trades": 0}
    wins, losses = r[r > 0], r[r < 0]
    std = float(r.std(ddof=1)) if n > 1 else float("nan")
    mean = float(r.mean())
    sharpe_trade = mean / std if std and not math.isnan(std) and std > 0 else float("nan")
    avg_bars = float(pd.Series(bars_held).mean()) if bars_held is not None and len(bars_held) else float("nan")
    sharpe_ann = (
        sharpe_trade * math.sqrt(TRADING_DAYS_PER_YEAR / avg_bars)
        if avg_bars and not math.isnan(avg_bars) and not math.isnan(sharpe_trade) else float("nan")
    )
    return {
        "n_trades": n,
        "hit_rate": round(float((r > 0).mean()), 4),
        "mean_return": round(mean, 5),
        "median_return": round(float(r.median()), 5),
        "std_return": round(std, 5) if not math.isnan(std) else None,
        "avg_win": round(float(wins.mean()), 5) if len(wins) else None,
        "avg_loss": round(float(losses.mean()), 5) if len(losses) else None,
        "profit_factor": round(float(wins.sum() / -losses.sum()), 3) if len(losses) and losses.sum() else None,
        "sharpe_per_trade": round(sharpe_trade, 4) if not math.isnan(sharpe_trade) else None,
        "sharpe_annualised_approx": round(sharpe_ann, 3) if not math.isnan(sharpe_ann) else None,
        "avg_bars_held": round(avg_bars, 2) if not math.isnan(avg_bars) else None,
    }


def equity_curve(trades: pd.DataFrame, fraction: float = 0.10) -> pd.Series:
    """
    Compound trades in exit-date order, risking `fraction` of equity on each.

    Returns equity indexed by exit date (one point per date — trades closing on
    the same day are compounded together), starting at 1.0.
    """
    if trades.empty:
        return pd.Series([1.0], dtype=float)
    growth = (1 + fraction * trades["return_pct"].astype(float)).groupby(
        pd.to_datetime(trades["exit_date"])).prod().sort_index()
    eq = growth.cumprod()
    return pd.concat([pd.Series([1.0], index=[eq.index[0] - pd.Timedelta(days=1)]), eq])


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough decline as a negative fraction (e.g. -0.12)."""
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    return round(float((equity / peak - 1).min()), 5)


def random_entry_baseline(
    candidate_returns: pd.Series,
    n_trades: int,
    trials: int = 1000,
    seed: int = 7,
) -> dict:
    """
    Distribution of mean trade return when `n_trades` are drawn at random
    (without replacement) from all candidate decisions.

    Returns the null distribution's mean, 5th/95th percentiles, and the draws.
    """
    pool = pd.Series(candidate_returns, dtype=float).dropna().to_numpy()
    if n_trades <= 0 or len(pool) < n_trades:
        return {"trials": 0}
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(pool, size=n_trades, replace=False).mean() for _ in range(trials)])
    return {
        "trials": trials,
        "null_mean": round(float(means.mean()), 5),
        "null_p05": round(float(np.percentile(means, 5)), 5),
        "null_p95": round(float(np.percentile(means, 95)), 5),
        "draws": means,
    }


def empirical_p_value(observed_mean: float, null_draws: np.ndarray) -> Optional[float]:
    """One-sided p-value: share of random draws with mean >= observed (with +1 smoothing)."""
    if null_draws is None or len(null_draws) == 0:
        return None
    return round(float((np.sum(null_draws >= observed_mean) + 1) / (len(null_draws) + 1)), 4)


def information_coefficient(scores: pd.Series, returns: pd.Series) -> dict:
    """
    Spearman rank correlation between score and subsequent trade return,
    computed over every candidate decision (not just the gated ones).
    """
    df = pd.DataFrame({"s": scores, "r": returns}).dropna()
    n = len(df)
    if n < 10 or df["s"].nunique() < 2:
        return {"ic": None, "n": n}
    ic = float(df["s"].rank().corr(df["r"].rank()))
    t = ic * math.sqrt((n - 2) / max(1e-12, 1 - ic ** 2))
    return {"ic": round(ic, 4), "t_stat": round(t, 2), "n": n}


def calibration_table(
    scores: pd.Series,
    returns: pd.Series,
    bins: tuple = (0, 4, 5, 6, 6.5, 7, 8, 10.01),
) -> pd.DataFrame:
    """Mean return and hit rate per score bucket — a calibrated scorer is monotonic."""
    df = pd.DataFrame({"score": scores, "ret": returns}).dropna()
    if df.empty:
        return pd.DataFrame(columns=["bucket", "n", "mean_return", "hit_rate"])
    df["bucket"] = pd.cut(df["score"], bins=list(bins), right=False)
    g = df.groupby("bucket", observed=True)["ret"]
    out = pd.DataFrame({
        "n": g.size(),
        "mean_return": g.mean().round(5),
        "hit_rate": g.apply(lambda x: round(float((x > 0).mean()), 4)),
    }).reset_index()
    out["bucket"] = out["bucket"].astype(str)
    return out
