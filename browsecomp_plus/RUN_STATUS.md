# BrowseComp-Plus-200 run status

Updated: 2026-12-14 (Asia/Shanghai)

## Completed

- Existing Main–Sub architecture mapped; no duplicate agent implementation introduced.
- Official repository pinned at `046949032b0328319cc9a02663a759ec601d9402`.
- Fixed, result-independent 200-ID manifest generated from all 830 official IDs.
- Official BM25 compatibility adapter implemented.
- A/B/C/D and E/F matched-budget configurations defined.
- Fixed Qwen3-32B answer-generation stage wired in for all configurations.
- Official Qwen3-32B grader prompt/parser copied exactly, with API transport only.
- Strict coverage checks, failure taxonomy, efficiency aggregation, paired bootstrap, and rebuttal-summary generation implemented.
- Qrel-grounded search-depth/retry analysis implemented without inferring unavailable pre-retry answer correctness.
- Synthetic end-to-end tests pass for export, aggregation, bootstrap, grader parsing, and behavior analysis.

## Execution status

The server runs on the fixed, seed-42 200-query subset completed and were
scored on all 200 questions. Full setup, aggregate metrics, retained runtime
configs, and invocation metadata are in
[`EXPERIMENT_RECORDS.md`](EXPERIMENT_RECORDS.md) and `results/`.

- The Qwen3-1.7B/Qwen3-32B A/B/C/D matrix used the fixed official BM25 corpus,
  top-k=3, and a 512-token snippet cap. Official judge scores were 3.0%, 3.0%,
  3.0%, and 4.5%, respectively. Paired bootstrap estimates are small and
  uncertain; D-B was +1.5 points (95% CI [-1.0, +4.0]).
- A separate Qwen3-235B-A22B-Thinking-2507/Qwen3-32B role swap used the dense
  Qwen3-Embedding-8B retriever on the same 200 IDs. Config G (32B Main, 235B
  Sub) scored 18.0%; config H (235B Main, 32B Sub) scored 6.5%.
- Exploratory GLM-5.3-Flash and Qwen3-1.7B-SFT runs on 40 queries are also
  recorded. They have trajectory EM/F1 summaries only and were not evaluated
  with the official benchmark judge.
- The common 20-query A/B/C/D sanity results and the Qrel-grounded B/D retry
  analysis are retained with the main run records. They are descriptive and
  not treated as conclusive estimates.
- The E/F frontier-model phase and further SFT holdout runs are configuration
  targets only; they are not claimed as completed results in this record.

No raw question text, decrypted benchmark file, source corpus, per-query
trajectories, or prediction files are included in the GitHub records.
