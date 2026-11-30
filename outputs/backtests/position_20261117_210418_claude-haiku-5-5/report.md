# Position-stream backtest (fundamentals)

Generated 2026-11-17T21:04:18 · 35 tickers · decisions every 10 trading days · gate 7.0 · top-5 · returns are **excess over SPY** for the same holding window

## Out-of-sample: 2026-07-09 → 2026-11-17

350 candidates on 10 dates. Average candidate: +0.79% vs SPY (raw -0.48%). 46% of trades were still open at the end of the data (marked to the last close).

| Signal | Strategy | Trades | Hit rate (vs SPY) | Mean excess | Random mean | p vs random | Per-date IC (t) |
|---|---|---|---|---|---|---|---|
| Rubric as plain code | gate ≥ 7.0 | 86 | 47.7% | -0.63% | +0.77% | 0.9121 | -0.0226 (-0.53) |
| Rubric as plain code | top-5 per date | 50 | 50.0% | -0.36% | +0.75% | 0.7752 | |
| LLM fundamentals agent | gate ≥ 7.0 | 52 | 38.5% | -2.10% | +0.77% | 0.989 | -0.0207 (-0.36) |
| LLM fundamentals agent | top-5 per date | 50 | 34.0% | -2.48% | +0.75% | 0.991 | |

- Rubric as plain code top-5: 8 distinct names across 10 dates, 7% average turnover between dates.
- LLM fundamentals agent top-5: 9 distinct names across 10 dates, 13% average turnover between dates.

## In-sample (rules only): 2023-01-18 → 2026-09-08

2846 candidates on 87 dates. Average candidate: -0.61% vs SPY (raw +2.73%). 0% of trades were still open at the end of the data (marked to the last close).

| Signal | Strategy | Trades | Hit rate (vs SPY) | Mean excess | Random mean | p vs random | Per-date IC (t) |
|---|---|---|---|---|---|---|---|
| Rubric as plain code | gate ≥ 7.0 | 713 | 37.3% | -1.77% | -0.58% | 1.0 | -0.0329 (-1.45) |
| Rubric as plain code | top-5 per date | 430 | 37.4% | -2.01% | -0.60% | 0.997 | |

- Rubric as plain code top-5: 21 distinct names across 86 dates, 9% average turnover between dates.

## LLM scoring

Model `claude-haiku-5-5` · effort `medium` · sync · 350/350 scored · 0 failed · original cost $0.0879

LLM vs rubric-as-code: Spearman 0.8688, same gate decision on 88.0% of 350 decisions.

## Better, or just stricter?

The LLM passed 52 candidates. Raising the rules gate to 7.55 to match gives 54 trades, mean excess -0.04%, p vs random 0.7323.

## How to read this

- **Excess return**: trade return minus SPY's return over the same entry→exit window.
- **Per-date IC**: on each decision date, rank correlation of score vs excess return across names; averaged over dates (t-stat in brackets). Positive = higher scores did better that day.
- Fundamentals are from the latest *annual* report filed on or before each date (free FMP tier: 5 fiscal years). Valuation uses that day's price. Inputs to the LLM are ratios only — no ticker, date or dollar amounts.
- Live exit rules: 12% stop, sell ⅓ at +20% and ⅓ at +40%, rest at 75 days. Holding periods overlap across dates, so p-values are optimistic.
- Only the fundamentals component is tested; macro, ownership and sentiment are not point-in-time.

![Calibration](calibration.png)

![Top-K vs random](topk_null.png)
