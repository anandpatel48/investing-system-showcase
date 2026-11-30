# Backtest report

Generated 2026-11-17T20:21:17 · universe AAPL, MSFT, NVDA, TSLA, AMZN, META, GOOGL, AMD, PLTR, SOFI · gate 6.5 · decisions every 5 bars

## Out-of-sample: 2026-07-01 → 2026-11-16

200 candidate decisions. Buy-and-hold over the same window: SPY -0.53%, equal-weight universe +1.23%.

| Signal | Trades | Hit rate | Mean trade | Random-entry mean | p (vs random) | IC | Sharpe (ann., approx) | Max DD (10% sizing) |
|---|---|---|---|---|---|---|---|---|
| Rules baseline | 97 | 47.4% | -0.41% | -0.23% | 0.6603 | -0.0164 | -0.643 | -7.1% |
| LLM agent | 33 | 57.6% | +0.56% | -0.25% | 0.1838 | 0.0073 | 0.819 | -2.7% |

## In-sample (rules only): 2024-01-02 → 2026-07-01

1250 candidate decisions. Buy-and-hold over the same window: SPY +62.54%, equal-weight universe +179.13%.

| Signal | Trades | Hit rate | Mean trade | Random-entry mean | p (vs random) | IC | Sharpe (ann., approx) | Max DD (10% sizing) |
|---|---|---|---|---|---|---|---|---|
| Rules baseline | 677 | 52.4% | +0.37% | +0.51% | 0.8272 | -0.0516 | 0.504 | -12.7% |

## LLM scoring

Model `claude-haiku-5-5` · effort `medium` · mode `sync` · 200/200 scored · 0 failed · 0 skipped (budget) · 200 from local cache · cost this run $0.0000 (original cost of these calls $0.0451)

LLM vs rules: Spearman 0.9409, same gate decision on 68.0% of 200 decisions.

## Better, or just stricter?

The LLM took 33 trades. Raising the rules gate to 7.5 so the rubric-as-code is equally selective gives 39 trades, hit rate 56.4%, mean trade +0.50%, p vs random 0.1748.

## How to read this

- **p (vs random)**: share of 1,000 random draws (same number of trades, same candidate pool, same exit rules) that did at least as well. Decisions on the same date are correlated, so treat this as optimistic.
- **IC**: Spearman correlation between score and trade return across *all* candidates.
- Entries at next open; stop beats target on the same bar; 5 bps slippage per side.
- Only the technical sub-score is tested; news/Reddit/options are not point-in-time.
- LLM inputs are anonymised (no ticker, prices rebased to 100) and limited to dates after `2026-07-01` to reduce training-data leakage.

![Equity](equity.png)

![Calibration](calibration.png)

![Null distribution](null_distribution.png)
