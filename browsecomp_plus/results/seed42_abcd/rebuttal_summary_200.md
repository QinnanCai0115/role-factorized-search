# BrowseComp-Plus-200 rebuttal summary

## Experimental setup

- Benchmark: BrowseComp-Plus, fixed 200-query seed-42 subset.
- Retriever: official fixed corpus and BM25 index; top-k=3 per call.
- Search budget: Main rounds=4, Sub turns=4, maximum delegated queries per round=3.
- Models: within-family Qwen3-1.7B/Qwen3-32B 2x2 capacity allocation.
- Answer generator: fixed Qwen3-32B for all configurations.
- Primary metric: official BrowseComp-Plus Qwen3-32B judge accuracy.
- Statistics: paired question-level bootstrap, 10,000 resamples, seed=42.

## Main result

- Delegation gain (B - A): +0.00 points (95% CI [-2.50, +2.50]).
- Execution gain (C - A): +0.00 points (95% CI [-2.50, +2.50]).
- Execution gain under strong delegation (D - B): +1.50 points (95% CI [-1.00, +4.00]).
- Allocation gap (B - C): +0.00 points (95% CI [-2.50, +2.50]).
- ΔD/ΔE is not reported because |ΔE| is below 0.5 point and the ratio would be unstable.

## Interpretation

Delegation and execution capacity have similar observed gains on BrowseComp-Plus.
