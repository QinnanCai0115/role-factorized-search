# BrowseComp-Plus-200 rebuttal experiment

This directory adds a dataset/retrieval adapter around the existing hierarchical Main–Sub agent. It does not duplicate or redesign the agent. See [IMPLEMENTATION_MAP.md](IMPLEMENTATION_MAP.md) and [configs/experiment_matrix.json](configs/experiment_matrix.json).

## Current status

Completed run summaries and their scope are documented in
[`EXPERIMENT_RECORDS.md`](EXPERIMENT_RECORDS.md). The retained result files
contain aggregate metrics and run metadata, not raw benchmark text or agent
trajectories.

- Pinned official code: `texttron/BrowseComp-Plus` commit `046949032b0328319cc9a02663a759ec601d9402`.
- Official qrels verified: 830 unique questions, 2,407 gold-document judgments, and 5,064 evidence-document judgments.
- No standard `BrowseComp-Plus-200` split was found. The committed ID-only manifest uses a result-independent seed-42 SHA-256 ranking of all official IDs.
- Plaintext questions/answers, corpus/index assets, and experiment outputs are gitignored.
- The Linux/GPU host completed the 200-query A/B/C/D BM25 matrix and the G/H dense-retrieval role swap after smoke and sanity checks. Aggregate results are recorded in `EXPERIMENT_RECORDS.md`.
- The local Windows machine still lacks Java 21 and Pyserini; run the experiments on the prepared Linux/GPU host, or install the documented dependencies before rerunning locally.
- The frontier E/F matrix is configured but not claimed as completed.

## 1. Prepare official assets

On the Linux execution host, provide Python 3.10, Java 21, `datasets`, `huggingface_hub`, Pyserini, FastAPI, Uvicorn, and Transformers. Then run:

```bash
cd /path/to/role-factorized-search-push
bash browsecomp_plus/setup_official_assets.sh
```

The script checks the pinned official source, decrypts the 830 questions locally, downloads only the official BM25 index, and materializes `data/browsecomp_plus/bcplus_200.jsonl` from the committed manifest. Stored raw documents in the official Lucene index form the fixed corpus used by the agent; live web search is never used.

If the execution host already has the official corpus parquet shards but cannot reach Hugging Face, build the same fixed-corpus BM25 index locally:

```bash
python browsecomp_plus/prepare_bm25_collection.py \
  --corpus-dir external/BrowseComp-Plus/corpus \
  --output-dir runtime/bm25_collection

python -m pyserini.index.lucene \
  --collection JsonCollection \
  --input runtime/bm25_collection \
  --index runtime/indexes/bm25 \
  --generator DefaultLuceneDocumentGenerator \
  --threads 8 \
  --storePositions --storeDocvectors --storeRaw
```

The pinned corpus contains exactly 100,195 documents; the conversion script verifies both this count and unique document IDs before indexing.

## 2. Start BM25

```bash
python browsecomp_plus/bm25_server.py \
  --index-path runtime/indexes/bm25 \
  --host 127.0.0.1 \
  --port 8766 \
  --default-top-k 3 \
  --snippet-max-tokens 512

curl --fail http://127.0.0.1:8766/health
```

The service exposes the existing runner's `POST /search` schema and an official-style `POST /retrieve` schema. Main and Sub remain backend-agnostic.

## 3. Model services

Reuse the paper checkpoints and endpoint names recorded in the matrix:

- Qwen3-1.7B: `http://127.0.0.1:18101/v1`, served as `Qwen3-1.7B`;
- Qwen3-32B: `http://127.0.0.1:18100/v1`, served as `Qwen3-32B`;
- Qwen3-1.7B-SFT: `http://127.0.0.1:8010/v1`, served as `qwen3_1p7b_policy_sft`;
- frontier API credentials: existing `.secrets/deepseek.env`.

Fixed answer generation and the official judge reuse the Qwen3-32B service after trajectory collection. The launcher consumes existing services; it does not silently start or replace models.

Before any model call, require the phase-1 preflight to pass:

```bash
python browsecomp_plus/preflight.py --phase 1
```

It checks the exact 200-ID dataset order, pinned official checkout, qrels, BM25 index, Java/Python dependencies, model names exposed by each endpoint, and retriever health. `--skip-services` is available only for asset preparation diagnostics and is not sufficient to authorize a smoke run.

## 4. Five-sample smoke test

```bash
python browsecomp_plus/run_config.py --config A --stage all --limit 5 --workers 2
```

Inspect:

```text
outputs/browsecomp_plus_200/trajectories/A/run.log
outputs/browsecomp_plus_200/trajectories/A/orchestrator_traces.jsonl
outputs/browsecomp_plus_200/predictions_raw/A/qwen32_final.jsonl
outputs/browsecomp_plus_200/predictions/A/export_report.json
```

Stop if there are missing IDs, empty final answers, retrieval/model errors, or context overflows.

## 5. Common 20-sample A/B/C/D sanity check

```bash
for config in A B C D; do
  python browsecomp_plus/run_config.py \
    --config "$config" \
    --stage all \
    --limit 20 \
    --workers 4 \
    --overwrite-export
done
```

`--overwrite-export` refreshes only derived official-format JSON. Raw trajectories and final-answer calls remain resumable.

## 6. Full 2x2 experiment

Run only after the previous checks pass:

```bash
for config in A B C D; do
  python browsecomp_plus/run_config.py \
    --config "$config" \
    --stage all \
    --limit 200 \
    --workers 8 \
    --overwrite-export
done
```

| Label | Delegator | Executor |
|---|---|---|
| A | Qwen3-1.7B | Qwen3-1.7B |
| B | Qwen3-32B | Qwen3-1.7B |
| C | Qwen3-1.7B | Qwen3-32B |
| D | Qwen3-32B | Qwen3-32B |

## 7. Official evaluation

The evaluator retains the pinned official grader prompt, parser, and decoding defaults. It changes only transport from in-process vLLM to the existing Qwen3-32B OpenAI-compatible service.

```bash
for config in A B C D; do
  python browsecomp_plus/evaluate_official_api.py \
    --input-dir "outputs/browsecomp_plus_200/predictions/$config" \
    --output-dir "outputs/browsecomp_plus_200/metrics/official/$config" \
    --ground-truth external/BrowseComp-Plus/data/browsecomp_plus_decrypted.jsonl \
    --qrel-evidence external/BrowseComp-Plus/topics-qrels/qrel_evidence.txt \
    --qrel-golds external/BrowseComp-Plus/topics-qrels/qrel_golds.txt \
    --api-url http://127.0.0.1:18100/v1 \
    --model Qwen3-32B \
    --workers 8
done
```

Judge/parser failures remain `EVAL_ERROR`; they are not silently counted as ordinary wrong answers.

## 8. Aggregate and bootstrap

```bash
python browsecomp_plus/summarize_results.py \
  --prediction-root outputs/browsecomp_plus_200/predictions \
  --official-eval-root outputs/browsecomp_plus_200/metrics/official \
  --manifest data/browsecomp_plus/bcplus_200_ids.json \
  --configs A B C D \
  --output outputs/browsecomp_plus_200/metrics/summary.json \
  --table outputs/browsecomp_plus_200/tables/main_results.md

python browsecomp_plus/paired_bootstrap.py \
  --metrics outputs/browsecomp_plus_200/metrics/summary.json \
  --matrix browsecomp_plus/configs/experiment_matrix.json \
  --resamples 10000 \
  --seed 42 \
  --output outputs/browsecomp_plus_200/bootstrap/paired_bootstrap.json \
  --rebuttal-summary outputs/browsecomp_plus_200/rebuttal_summary.md
```

Bootstrap resamples matched question IDs and reports B-A, C-A, D-B, and B-C. ΔD/ΔE is omitted when `|ΔE| < 0.5` point.

For the secondary strong-delegator executor analysis (B versus D), run:

```bash
python browsecomp_plus/analyze_behavior.py \
  --trace-root outputs/browsecomp_plus_200/trajectories \
  --official-eval-root outputs/browsecomp_plus_200/metrics/official \
  --manifest data/browsecomp_plus/bcplus_200_ids.json \
  --qrel-evidence external/BrowseComp-Plus/topics-qrels/qrel_evidence.txt \
  --configs B D \
  --baseline-config B \
  --comparison-config D \
  --output outputs/browsecomp_plus_200/metrics/behavior.json \
  --table outputs/browsecomp_plus_200/tables/behavior.md
```

Retry success is defined only by newly retrieved official evidence. Answer recovery after retry is deliberately left unavailable because the current traces do not contain independently judged pre-retry answers.

## 9. Phase-2 SFT validation

Only after A/B/C/D and their evaluation finish:

```bash
python browsecomp_plus/run_config.py --config E --stage all --limit 200 --workers 8 --overwrite-export
python browsecomp_plus/run_config.py --config F --stage all --limit 200 --workers 8 --overwrite-export
```

Evaluate E/F with section 7, aggregate with `--configs A B C D E F`, and rerun bootstrap with `--include-ef`.

## Output layout

```text
outputs/browsecomp_plus_200/
  manifest/
  configs/
  trajectories/
  predictions_raw/
  predictions/
  metrics/
  bootstrap/
  logs/
  tables/
  rebuttal_summary.md
```

Every prediction retains retrieved document IDs, model/config metadata, Main/Sub tokens, answer-generator tokens, delegation/search/turn counts, latency, and a typed failure field.
