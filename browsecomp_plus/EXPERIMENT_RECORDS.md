# BrowseComp-Plus experiment records

These records summarize completed server runs on the fixed, result-independent
seed-42 subset of 200 official question IDs. The official primary metric is
accuracy from the fixed Qwen3-32B judge. The benchmark pipeline retrieves at
most three documents per search and passes each document as a snippet capped at
512 tokenizer tokens.

## Main capacity-allocation matrix: A/B/C/D

Retriever: official BM25 index. Main rounds=4, executor turns=4, at most three
delegated queries per round, and at most four searches per subtask. The answer
generator and official judge were Qwen3-32B in every arm. A/B/C/D vary the
delegator and executor between Qwen3-1.7B and Qwen3-32B.

| Config | Delegator | Executor | Official score | Normalized EM | Evidence recall | Gold-document recall | Searches/question | Sub tokens/question | Mean latency (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | Qwen3-1.7B | Qwen3-1.7B | 3.0% | 2.5% | 1.63% | 3.52% | 3.46 | 17,536 | 39.0 |
| B | Qwen3-32B | Qwen3-1.7B | 3.0% | 2.0% | 4.17% | 6.02% | 4.06 | 21,521 | 197.7 |
| C | Qwen3-1.7B | Qwen3-32B | 3.0% | 1.5% | 3.10% | 3.74% | 5.33 | 33,549 | 185.4 |
| D | Qwen3-32B | Qwen3-32B | 4.5% | 4.0% | 7.46% | 9.13% | 7.10 | 43,284 | 392.0 |

The paired question-level bootstrap used 10,000 resamples with seed 42. The
reported score differences were B-A = 0.0 points (95% CI [-2.5, +2.5]), C-A =
0.0 points ([-2.5, +2.5]), D-B = +1.5 points ([-1.0, +4.0]), and B-C = 0.0
points ([-2.5, +2.5]). The overall scores are low, and these intervals do not
establish a reliable capacity-allocation advantage.

The 20-query sanity results are available in
[`seed42_abcd/main_results_20.md`](results/seed42_abcd/main_results_20.md).
The 200-query aggregate and event log are in the same folder. Runtime configs
were retained for A and C; B and D are defined by the checked-in experiment
matrix.

## Dense-retrieval role swap: G/H

This separate 200-query run used the official Qwen3-Embedding-8B dense index,
the same ID subset, top-k=3, and the same 512-token snippet cap. Both arms used
Qwen3-32B as answer generator and judge.

| Config | Main / delegator | Sub / executor | Official score | Normalized EM | Evidence recall | Searches/question | Sub tokens/question | Mean latency (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| G | Qwen3-32B | Qwen3-235B-A22B-Thinking-2507 | 18.0% | 15.5% | 19.77% | 6.38 | 52,412 | 443.3 |
| H | Qwen3-235B-A22B-Thinking-2507 | Qwen3-32B | 6.5% | 5.0% | 8.79% | 2.39 | 13,640 | 501.0 |

The observed difference is +11.5 points for G over H on this subset. It is a
descriptive comparison; no confidence interval is included in the retained
role-swap output. Config H's resolved runtime snapshot and the full aggregate
are in [`seed42_qwen235_role_swap/`](results/seed42_qwen235_role_swap/); both
arms' model assignments are specified in the checked-in dense role-swap matrix.

## GLM-5.3-Flash holdout runs

Additional 40-query runs compared Qwen3-32B and GLM-5.3-Flash role assignments,
and tested a Qwen3-1.7B-SFT executor. The retained trajectory summaries report
normalized exact match (EM) and token F1; they were not scored by the official
BrowseComp-Plus judge, so they are exploratory and should not be compared
directly with the official-score tables above.

These configs set `prompt_profile` to `browsecomp_delegation`. The runner passes
that value as `TWO_STAGE_PROMPT_PROFILE`, and the shared prompt module selects
the corresponding BrowseComp delegation prompt. The checked-in runner and
prompt source match the SHA-256 fingerprints retained in the resolved run
config.

| Config | Main / delegator | Sub / executor | Samples | Trajectory EM | Trajectory F1 | Fixed Qwen3-32B final EM | Fixed final F1 |
|---|---|---|---:|---:|---:|---:|---:|
| B | Qwen3-32B | GLM-5.3-Flash | 40 | 15.0% | 20.54% | — | — |
| C | GLM-5.3-Flash | GLM-5.3-Flash | 40 | 42.5% | 49.58% | — | — |
| D | GLM-5.3-Flash | Qwen3-1.7B-SFT | 40 | 40.0% | 49.09% | 42.5% | 52.47% |

The retained summaries and A/C resolved configurations, including
`resolved_config_A.json`, are under
[`glm53_holdout40/`](results/glm53_holdout40/). These holdout scores are
exploratory and do not have paired official-judge estimates.

## Provenance and scope

- Subset manifest: `data/browsecomp_plus/bcplus_200_ids.json`.
- Main-matrix manifest SHA-256: `705e37633e549266ec53b8df9b331367c96c6fbd65ca85bd455da6a6de0627e`.
- The server invocation log records A/B/C/D sanity and 200-query runs, matrix
  and manifest hashes, and the source Git commit recorded at run time.
- The checked-in aggregate JSON retains per-question correctness and retrieval
  recall indicators keyed only by official question IDs. Raw prompts, answers,
  retrieved text, and trajectories are excluded.
- These runs returned bounded snippets; they did not use a full-document
  `visit()` operation.
