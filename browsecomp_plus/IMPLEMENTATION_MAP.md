# BrowseComp-Plus implementation map

The integration reuses the existing Main–Sub execution path. No agent architecture is duplicated.

```text
Main / Delegator:
  scripts/examples/search_r1_like/generate_sft_rollout.py
  verl/utils/two_stage_prompts.py

Sub / Executor:
  scripts/examples/search_r1_like/generate_sft_rollout.py::run_policy_tool_loop
  verl/utils/two_stage_prompts.py

Retriever client:
  scripts/examples/search_r1_like/generate_sft_rollout.py::call_retrieval_service
  scripts/examples/search_r1_like/generate_sft_rollout.py::run_search_tool

BrowseComp-Plus BM25 adapter:
  browsecomp_plus/bm25_server.py
  external/BrowseComp-Plus/searcher/searchers/bm25_searcher.py

Fixed Answer Generator:
  scripts/examples/search_r1_like/rerun_final_backbone_with_qwen32b.py

Benchmark loader / fixed subset:
  browsecomp_plus/prepare_dataset.py
  data/browsecomp_plus/bcplus_200_ids.json

Official evaluation:
  external/BrowseComp-Plus/scripts_evaluation/evaluate_run.py

Experiment export / aggregation:
  browsecomp_plus/export_official_runs.py
  browsecomp_plus/summarize_results.py
  browsecomp_plus/paired_bootstrap.py

Model and budget configuration:
  browsecomp_plus/configs/experiment_matrix.json
  scripts/examples/search_r1_like/run_generate_sft_rollout_val900_api_policy.sh

Trajectory / token / retrieval logging:
  generate_sft_rollout.py output files:
    policy_rounds.jsonl
    orchestrator_traces.jsonl
    summary.json

Current experiment launch path:
  browsecomp_plus/run_config.py
  scripts/examples/search_r1_like/run_generate_sft_rollout_val900_api_policy.sh
```

## Control decisions

- The repository's paper-scale budget is retained: four Main rounds, four Sub assistant turns, at most three delegated queries per Main round, one retrieval call per Sub turn, and BM25 top-3 results per retrieval call.
- All arms use the same official BrowseComp-Plus BM25 index and compatibility server.
- Qwen3-32B is retained as the fixed post-hoc answer generator for every arm.
- The primary metric is the official BrowseComp-Plus Qwen3-32B judge accuracy. Normalized EM is supplementary only.
- Retrieval recall is computed against both `qrel_golds.txt` and `qrel_evidence.txt`.
- The 200-query subset is selected once, before running models, using a seed-42 SHA-256 ranking of all 830 official query IDs. No result-dependent reselection is allowed.
