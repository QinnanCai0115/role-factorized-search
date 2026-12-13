#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OFFICIAL_DIR="${OFFICIAL_DIR:-$PROJECT_DIR/external/BrowseComp-Plus}"
OFFICIAL_COMMIT="046949032b0328319cc9a02663a759ec601d9402"
PYTHON_BIN="${PYTHON_BIN:-python}"
HF_CLI="${HF_CLI:-}"

if [ ! -d "$OFFICIAL_DIR/.git" ]; then
  mkdir -p "$(dirname "$OFFICIAL_DIR")"
  git clone https://github.com/texttron/BrowseComp-Plus.git "$OFFICIAL_DIR"
  git -C "$OFFICIAL_DIR" checkout "$OFFICIAL_COMMIT"
fi

actual_commit="$(git -C "$OFFICIAL_DIR" rev-parse HEAD)"
if [ "$actual_commit" != "$OFFICIAL_COMMIT" ]; then
  echo "Official checkout is at $actual_commit, expected $OFFICIAL_COMMIT." >&2
  echo "Refusing to change an existing checkout automatically." >&2
  exit 2
fi

"$PYTHON_BIN" -c 'import datasets, huggingface_hub' >/dev/null 2>&1 || {
  echo "Missing setup dependencies. Install them in a small environment:" >&2
  echo "  python -m pip install datasets huggingface_hub" >&2
  exit 3
}

mkdir -p "$OFFICIAL_DIR/data" "$PROJECT_DIR/runtime/indexes" "$PROJECT_DIR/data/browsecomp_plus"

if [ -z "$HF_CLI" ]; then
  if command -v hf >/dev/null 2>&1; then
    HF_CLI="hf"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_CLI="huggingface-cli"
  else
    echo "Neither hf nor huggingface-cli is available on PATH." >&2
    exit 4
  fi
fi

"$PYTHON_BIN" "$OFFICIAL_DIR/scripts_build_index/decrypt_dataset.py" \
  --output "$OFFICIAL_DIR/data/browsecomp_plus_decrypted.jsonl" \
  --generate-tsv "$OFFICIAL_DIR/topics-qrels/queries.tsv"

"$HF_CLI" download Tevatron/browsecomp-plus-indexes \
  --repo-type dataset \
  --include 'bm25/*' \
  --local-dir "$PROJECT_DIR/runtime/indexes"

"$PYTHON_BIN" "$SCRIPT_DIR/prepare_dataset.py" \
  --decrypted-jsonl "$OFFICIAL_DIR/data/browsecomp_plus_decrypted.jsonl" \
  --qrel-golds "$OFFICIAL_DIR/topics-qrels/qrel_golds.txt" \
  --qrel-evidence "$OFFICIAL_DIR/topics-qrels/qrel_evidence.txt" \
  --manifest-output "$PROJECT_DIR/data/browsecomp_plus/bcplus_200_ids.json" \
  --dataset-output "$PROJECT_DIR/data/browsecomp_plus/bcplus_200.jsonl" \
  --size 200 \
  --seed 42

echo "Prepared official questions, BM25 index, and fixed BrowseComp-Plus-200 adapter."
