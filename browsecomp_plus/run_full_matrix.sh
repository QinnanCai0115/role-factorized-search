#!/usr/bin/env bash
set -euo pipefail

# Resume the strict 200-query A/B/C/D matrix serially.  Keep the worker count
# equal to the 20-query sanity run so latency measurements have one concurrency
# regime.  Every underlying stage is ID-resumable.

ROOT="${1:-/ai/cqn/role-factorized-search}"
PYTHON="${PYTHON:-/ai/cqn/miniconda3/envs/verl/bin/python}"
WORKERS="${WORKERS:-4}"

cd "$ROOT"

for config in A B C D; do
  echo "[$(date --iso-8601=seconds)] starting config $config"
  "$PYTHON" browsecomp_plus/run_config.py \
    --config "$config" \
    --stage all \
    --limit 200 \
    --workers "$WORKERS" \
    --python "$PYTHON" \
    --overwrite-export

  echo "[$(date --iso-8601=seconds)] evaluating config $config"
  "$PYTHON" browsecomp_plus/evaluate_official_api.py \
    --input-dir "outputs/browsecomp_plus_200/predictions/$config" \
    --output-dir "outputs/browsecomp_plus_200/metrics/official/$config" \
    --ground-truth external/BrowseComp-Plus/data/browsecomp_plus_decrypted.jsonl \
    --qrel-evidence external/BrowseComp-Plus/topics-qrels/qrel_evidence.txt \
    --qrel-golds external/BrowseComp-Plus/topics-qrels/qrel_golds.txt \
    --api-url http://127.0.0.1:18100/v1 \
    --model Qwen3-32B \
    --workers "$WORKERS"
done

"$PYTHON" browsecomp_plus/summarize_results.py \
  --prediction-root outputs/browsecomp_plus_200/predictions \
  --official-eval-root outputs/browsecomp_plus_200/metrics/official \
  --manifest data/browsecomp_plus/bcplus_200_ids.json \
  --configs A B C D \
  --output outputs/browsecomp_plus_200/metrics/summary.json \
  --table outputs/browsecomp_plus_200/tables/main_results.md

"$PYTHON" browsecomp_plus/paired_bootstrap.py \
  --metrics outputs/browsecomp_plus_200/metrics/summary.json \
  --matrix browsecomp_plus/configs/experiment_matrix.json \
  --resamples 10000 \
  --seed 42 \
  --output outputs/browsecomp_plus_200/bootstrap/paired_bootstrap.json \
  --rebuttal-summary outputs/browsecomp_plus_200/rebuttal_summary.md

"$PYTHON" browsecomp_plus/analyze_behavior.py \
  --trace-root outputs/browsecomp_plus_200/trajectories \
  --official-eval-root outputs/browsecomp_plus_200/metrics/official \
  --manifest data/browsecomp_plus/bcplus_200_ids.json \
  --qrel-evidence external/BrowseComp-Plus/topics-qrels/qrel_evidence.txt \
  --configs B D \
  --baseline-config B \
  --comparison-config D \
  --output outputs/browsecomp_plus_200/metrics/behavior.json \
  --table outputs/browsecomp_plus_200/tables/behavior.md

echo "[$(date --iso-8601=seconds)] full matrix complete"
