# BrowseComp-Plus-20 rebuttal summary

## Experimental setup

- Benchmark: BrowseComp-Plus, fixed 20-query seed-42 subset.
- Retriever: official fixed corpus and BM25 index; top-k=3 per call.
- Search budget: Main rounds=4, Sub turns=4, maximum delegated queries per round=3.
- Models: within-family Qwen3-1.7B/Qwen3-32B 2x2 capacity allocation.
- Answer generator: fixed Qwen3-32B for all configurations.
- Primary metric: official BrowseComp-Plus Qwen3-32B judge accuracy.
- Statistics: paired question-level bootstrap, 10,000 resamples, seed=42.

## Main result

- Delegation gain (B - A): +0.00 points (95% CI [+0.00, +0.00]).
- Execution gain (C - A): +10.00 points (95% CI [+0.00, +25.00]).
- Execution gain under strong delegation (D - B): +0.00 points (95% CI [+0.00, +0.00]).
- Allocation gap (B - C): -10.00 points (95% CI [-25.00, +0.00]).
- ΔD/ΔE = 0.00.

## Interpretation

Execution capacity yields the larger gain on BrowseComp-Plus; this may reflect harder retrieval, ambiguous delegated queries, longer execution horizons, or source-selection difficulty.
