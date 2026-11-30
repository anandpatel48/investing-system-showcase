# Technical agent — eval report

Dataset `technical_v1` · 40 items · effort `medium` · consistency: 10 items × 5 runs · spent $0.0335

| Model | Valid JSON | Grounded rationale | Rubric MAE | Gate agrees w/ rules | Score std (repeat) | Gate flips (repeat) | IC (n small) | $ / 1k calls | p50 latency |
|---|---|---|---|---|---|---|---|---|---|
| `claude-haiku-5-5` | 100.0% | 100.0% | 0.893 | 75.0% | 0.246 | 10.0% | -0.223 | 0.42 | 4035 ms |

Rules baseline IC on the same items: -0.182.

## Method

- Inputs are real point-in-time technicals from the backtest's out-of-sample window, anonymised.
- All graders are deterministic code (no LLM-as-judge).
- *Grounded*: every number in the rationale matches an input value (±2%) or a rubric constant.
- *Rubric MAE*: distance from the rubric applied mechanically — low means the model follows the written rubric; it is not a measure of predictive quality.
- *Gate flips*: share of repeated identical calls where the pass/fail decision changed.
