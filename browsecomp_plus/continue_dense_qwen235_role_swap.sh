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

# G/1264 (source index 81) produced a final-round <search> instead of a final
# answer. Back up the append-only answer file, remove just that row, and let the
# format-retry logic regenerate it. The rollout itself remains unchanged.
FINAL_G="$OUTPUT_ROOT/predictions_raw/G/qwen32_final.jsonl"
REPAIR_DIR="$OUTPUT_ROOT/repair_1264_$(date +%Y%m%dT%H%M%S)"
mkdir -p "$REPAIR_DIR"
cp "$FINAL_G" "$REPAIR_DIR/qwen32_final.before.jsonl"
cp "$OUTPUT_ROOT/predictions/G/1264.json" "$REPAIR_DIR/1264.prediction.before.json"
cp "$OUTPUT_ROOT/metrics/official/G/1264_eval.json" "$REPAIR_DIR/1264.eval.before.json"

"$PYTHON" - "$FINAL_G" <<'PY'
import json
import os
import sys
from pathlib import Path

path = Path(sys.argv[1])
tmp = path.with_suffix(path.suffix + ".tmp")
removed = 0
with path.open("r", encoding="utf-8") as src, tmp.open("w", encoding="utf-8") as dst:
    for line in src:
        row = json.loads(line)
        if int(row.get("source_index", -1)) == 81:
            removed += 1
            continue
        dst.write(json.dumps(row, ensure_ascii=False) + "\n")
if removed != 1:
    tmp.unlink(missing_ok=True)
    raise SystemExit(f"expected exactly one source_index=81 row, removed={removed}")
os.replace(tmp, path)
PY
rm -f "$OUTPUT_ROOT/predictions/G/1264.json" "$OUTPUT_ROOT/metrics/official/G/1264_eval.json"

echo "[$(date --iso-8601=seconds)] Repairing G final answer and evaluation"
"$PYTHON" browsecomp_plus/run_config.py \
  --matrix "$MATRIX" --config G --stage answer --limit 200 \
  --workers "$WORKERS" --python "$PYTHON"
"$PYTHON" browsecomp_plus/run_config.py \
  --matrix "$MATRIX" --config G --stage export --limit 200 \
  --workers "$WORKERS" --python "$PYTHON" --overwrite-export
evaluate_arm G

echo "[$(date --iso-8601=seconds)] Continuing H from 20 to 200 queries"
"$PYTHON" browsecomp_plus/run_config.py \
  --matrix "$MATRIX" --config H --stage all --limit 200 \
  --workers "$WORKERS" --python "$PYTHON" --overwrite-export
evaluate_arm H

"$PYTHON" browsecomp_plus/summarize_results.py \
  --prediction-root "$OUTPUT_ROOT/predictions" \
  --official-eval-root "$OUTPUT_ROOT/metrics/official" \
  --manifest data/browsecomp_plus/bcplus_200_ids.json \
  --configs G H \
  --output "$OUTPUT_ROOT/metrics/summary.json" \
  --table "$OUTPUT_ROOT/tables/main_results.md"

echo "[$(date --iso-8601=seconds)] Qwen235 role-swap continuation complete"
