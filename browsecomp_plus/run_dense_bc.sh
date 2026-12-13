#!/usr/bin/env bash
set -euo pipefail

# Validate the dense setup on 20 examples, then resume the same B/C runs to the
# complete fixed 200-query subset.  Every stage writes to a retriever-specific
# output root and is ID-resumable.

ROOT="${1:-/ai/cqn/role-factorized-search}"
PYTHON="${PYTHON:-/ai/cqn/miniconda3/envs/verl/bin/python}"
WORKERS="${WORKERS:-4}"
MATRIX="browsecomp_plus/configs/experiment_matrix_dense_qwen3_8b.json"
OUTPUT_ROOT="outputs/browsecomp_plus_200_dense_qwen3_embedding_8b"

cd "$ROOT"

evaluate_arm() {
  local config="$1"
  "$PYTHON" browsecomp_plus/evaluate_official_api.py \
    --input-dir "$OUTPUT_ROOT/predictions/$config" \
    --output-dir "$OUTPUT_ROOT/metrics/official/$config" \
    --ground-truth external/BrowseComp-Plus/data/browsecomp_plus_decrypted.jsonl \
    --qrel-evidence external/BrowseComp-Plus/topics-qrels/qrel_evidence.txt \
    --qrel-golds external/BrowseComp-Plus/topics-qrels/qrel_golds.txt \
    --api-url http://127.0.0.1:18100/v1 \
    --model Qwen3-32B \
    --workers "$WORKERS"
}

for config in B C; do
  echo "[$(date --iso-8601=seconds)] dense smoke: config $config (20 queries)"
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

for config in B C; do
  echo "[$(date --iso-8601=seconds)] dense full: config $config (200 queries)"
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
  --configs B C \
  --output "$OUTPUT_ROOT/metrics/summary.json" \
  --table "$OUTPUT_ROOT/tables/main_results.md"

echo "[$(date --iso-8601=seconds)] dense B/C experiment complete"
