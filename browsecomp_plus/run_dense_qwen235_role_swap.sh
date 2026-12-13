#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-/ai/cqn/role-factorized-search}"
PYTHON="${PYTHON:-/ai/cqn/miniconda3/envs/verl/bin/python}"
WORKERS="${WORKERS:-4}"
MATRIX="browsecomp_plus/configs/experiment_matrix_dense_qwen235_role_swap.json"
OUTPUT_ROOT="outputs/browsecomp_plus_200_dense_qwen235_role_swap"

cd "$ROOT"

evaluate_arm() {
  local config="$1"
  "$PYTHON" browsecomp_plus/evaluate_official_api.py \
    --input-dir "$OUTPUT_ROOT/predictions/$config" \
    --output-dir "$OUTPUT_ROOT/metrics/official/$config" \
    --ground-truth external/BrowseComp-Plus/data/browsecomp_plus_decrypted.jsonl \
    --qrel-evidence external/BrowseComp-Plus/topics-qrels/qrel_evidence.txt \
    --qrel-golds external/BrowseComp-Plus/topics-qrels/qrel_golds.txt \
    --api-url http://127.0.0.1:18200/v1 \
    --model Qwen3-32B \
    --workers "$WORKERS"
}

for config in G H; do
  echo "[$(date --iso-8601=seconds)] Qwen235 role-swap smoke: config $config (20 queries)"
  "$PYTHON" browsecomp_plus/run_config.py \
    --matrix "$MATRIX" \
    --config "$config" \
    --stage all \
    --limit 20 \
    --workers "$WORKERS" \
    --python "$PYTHON" \
    --overwrite-export
  evaluate_arm "$config"
done

for config in G H; do
  echo "[$(date --iso-8601=seconds)] Qwen235 role-swap full: config $config (200 queries)"
  "$PYTHON" browsecomp_plus/run_config.py \
    --matrix "$MATRIX" \
    --config "$config" \
    --stage all \
    --limit 200 \
    --workers "$WORKERS" \
    --python "$PYTHON" \
    --overwrite-export
  evaluate_arm "$config"
done

"$PYTHON" browsecomp_plus/summarize_results.py \
  --prediction-root "$OUTPUT_ROOT/predictions" \
  --official-eval-root "$OUTPUT_ROOT/metrics/official" \
  --manifest data/browsecomp_plus/bcplus_200_ids.json \
  --configs G H \
  --output "$OUTPUT_ROOT/metrics/summary.json" \
  --table "$OUTPUT_ROOT/tables/main_results.md"

echo "[$(date --iso-8601=seconds)] Qwen235 role-swap experiment complete"
