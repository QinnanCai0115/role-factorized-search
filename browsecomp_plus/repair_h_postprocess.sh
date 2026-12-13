#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-/ai/cqn/role-factorized-search}"
PYTHON="${PYTHON:-/ai/cqn/miniconda3/envs/verl/bin/python}"
WORKERS="${WORKERS:-4}"
MATRIX="browsecomp_plus/configs/experiment_matrix_dense_qwen235_role_swap.json"
OUTPUT_ROOT="outputs/browsecomp_plus_200_dense_qwen235_role_swap"

cd "$ROOT"
curl -fsS http://127.0.0.1:18200/v1/models >/dev/null

FINAL_H="$OUTPUT_ROOT/predictions_raw/H/qwen32_final.jsonl"
REPAIR_DIR="$OUTPUT_ROOT/repair_h_postprocess_$(date +%Y%m%dT%H%M%S)"
mkdir -p "$REPAIR_DIR/predictions" "$REPAIR_DIR/evals"
cp "$FINAL_H" "$REPAIR_DIR/qwen32_final.before.jsonl"

"$PYTHON" - "$FINAL_H" "$OUTPUT_ROOT" "$REPAIR_DIR" <<'PY'
import json
import os
import shutil
import sys
from pathlib import Path

final_path = Path(sys.argv[1])
output_root = Path(sys.argv[2])
repair_dir = Path(sys.argv[3])
tmp = final_path.with_suffix(final_path.suffix + ".tmp")
bad_qids = []
kept = 0
with final_path.open("r", encoding="utf-8") as src, tmp.open("w", encoding="utf-8") as dst:
    for line in src:
        row = json.loads(line)
        failed = bool(row.get("error")) or not str(row.get("qwen32b_final_answer") or "").strip()
        if failed:
            bad_qids.append(str(row.get("uid")))
            continue
        dst.write(json.dumps(row, ensure_ascii=False) + "\n")
        kept += 1

if kept != 20 or len(bad_qids) != 180:
    tmp.unlink(missing_ok=True)
    raise SystemExit(f"unexpected repair partition: kept={kept}, failed={len(bad_qids)}")
os.replace(tmp, final_path)

for qid in bad_qids:
    for source, backup in (
        (output_root / "predictions" / "H" / f"{qid}.json", repair_dir / "predictions" / f"{qid}.json"),
        (output_root / "metrics" / "official" / "H" / f"{qid}_eval.json", repair_dir / "evals" / f"{qid}_eval.json"),
    ):
        if source.exists():
            shutil.copy2(source, backup)
            source.unlink()

(repair_dir / "bad_qids.json").write_text(json.dumps(bad_qids, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"kept": kept, "removed_for_retry": len(bad_qids), "repair_dir": str(repair_dir)}))
PY

echo "[$(date --iso-8601=seconds)] Regenerating 180 H final answers"
"$PYTHON" browsecomp_plus/run_config.py \
  --matrix "$MATRIX" --config H --stage answer --limit 200 \
  --workers "$WORKERS" --python "$PYTHON"

echo "[$(date --iso-8601=seconds)] Exporting repaired H predictions"
"$PYTHON" browsecomp_plus/run_config.py \
  --matrix "$MATRIX" --config H --stage export --limit 200 \
  --workers "$WORKERS" --python "$PYTHON" --overwrite-export

echo "[$(date --iso-8601=seconds)] Evaluating repaired H predictions"
"$PYTHON" browsecomp_plus/evaluate_official_api.py \
  --input-dir "$OUTPUT_ROOT/predictions/H" \
  --output-dir "$OUTPUT_ROOT/metrics/official/H" \
  --ground-truth external/BrowseComp-Plus/data/browsecomp_plus_decrypted.jsonl \
  --qrel-evidence external/BrowseComp-Plus/topics-qrels/qrel_evidence.txt \
  --qrel-golds external/BrowseComp-Plus/topics-qrels/qrel_golds.txt \
  --api-url http://127.0.0.1:18200/v1 \
  --model Qwen3-32B \
  --workers "$WORKERS"

"$PYTHON" browsecomp_plus/summarize_results.py \
  --prediction-root "$OUTPUT_ROOT/predictions" \
  --official-eval-root "$OUTPUT_ROOT/metrics/official" \
  --manifest data/browsecomp_plus/bcplus_200_ids.json \
  --configs G H \
  --output "$OUTPUT_ROOT/metrics/summary.json" \
  --table "$OUTPUT_ROOT/tables/main_results.md"

echo "[$(date --iso-8601=seconds)] H postprocessing repair complete"
