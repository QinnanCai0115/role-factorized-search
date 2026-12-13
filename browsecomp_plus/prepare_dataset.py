#!/usr/bin/env python3
"""Create a fixed BrowseComp-Plus-200 manifest and runner-compatible JSONL.

The manifest can be created from the official qrels before decrypting questions.
Plaintext benchmark questions and answers are written only to the ignored local
dataset JSONL and are never embedded in the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


OFFICIAL_REPO = "https://github.com/texttron/BrowseComp-Plus"
OFFICIAL_DATASET = "Tevatron/browsecomp-plus"
OFFICIAL_CODE_COMMIT = "046949032b0328319cc9a02663a759ec601d9402"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decrypted-jsonl", type=Path)
    parser.add_argument("--qrel-golds", type=Path, required=True)
    parser.add_argument("--qrel-evidence", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--dataset-output", type=Path)
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest-only", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_qrels(path: Path) -> dict[str, list[str]]:
    qrels: dict[str, list[str]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            fields = raw.split()
            if not fields:
                continue
            if len(fields) != 4:
                raise ValueError(f"{path}:{line_number}: expected four TREC qrel fields")
            query_id, _, docid, relevance = fields
            if int(relevance) <= 0:
                continue
            qrels[str(query_id)].append(str(docid))
    return {qid: sorted(set(docids)) for qid, docids in qrels.items()}


def deterministic_rank(query_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}\0{query_id}".encode("utf-8")).hexdigest()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            yield value


def write_manifest(args: argparse.Namespace, golds: dict[str, list[str]], evidence: dict[str, list[str]]) -> dict[str, Any]:
    population = sorted(set(golds) | set(evidence))
    if len(population) != 830:
        raise ValueError(f"Expected 830 official query IDs, found {len(population)}")
    if args.size <= 0 or args.size > len(population):
        raise ValueError(f"Invalid subset size {args.size}")
    ranked = sorted(population, key=lambda qid: (deterministic_rank(qid, args.seed), qid))
    selected = ranked[: args.size]
    manifest = {
        "schema_version": 1,
        "benchmark": "BrowseComp-Plus",
        "official_repository": OFFICIAL_REPO,
        "official_code_commit": OFFICIAL_CODE_COMMIT,
        "official_dataset": OFFICIAL_DATASET,
        "population_size": len(population),
        "subset_size": len(selected),
        "selection_seed": args.seed,
        "selection_algorithm": "sort query IDs by sha256(f'{seed}\\0{query_id}'), then take the first N",
        "selection_is_result_independent": True,
        "qrel_golds_sha256": sha256_file(args.qrel_golds),
        "qrel_evidence_sha256": sha256_file(args.qrel_evidence),
        "query_ids": selected,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def write_dataset(
    source: Path,
    output: Path,
    manifest: dict[str, Any],
    golds: dict[str, list[str]],
    evidence: dict[str, list[str]],
) -> None:
    rows: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(source):
        qid = str(row.get("query_id") or "")
        if not qid:
            raise ValueError("Official dataset row is missing query_id")
        if qid in rows:
            raise ValueError(f"Duplicate official query_id: {qid}")
        rows[qid] = row
    if len(rows) != manifest["population_size"]:
        raise ValueError(f"Expected {manifest['population_size']} decrypted rows, found {len(rows)}")

    selected = list(manifest["query_ids"])
    missing = sorted(set(selected) - rows.keys())
    if missing:
        raise ValueError(f"Selected IDs missing from decrypted dataset: {missing[:10]}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for source_index, qid in enumerate(selected):
            row = rows[qid]
            question = str(row.get("query") or "").strip()
            answer = str(row.get("answer") or "").strip()
            if not question or not answer:
                raise ValueError(f"Query {qid} has an empty question or answer")
            adapted = {
                "source_index": source_index,
                "id": qid,
                "uid": qid,
                "query_id": qid,
                "question": question,
                "answer": answer,
                "ground_truth": {"target": answer},
                "dataset": "browsecomp_plus",
                "data_source": "browsecomp_plus",
                "gold_docids": golds.get(qid, []),
                "evidence_docids": evidence.get(qid, []),
            }
            handle.write(json.dumps(adapted, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    golds = load_qrels(args.qrel_golds)
    evidence = load_qrels(args.qrel_evidence)
    manifest = write_manifest(args, golds, evidence)
    if args.manifest_only:
        print(json.dumps({"manifest": str(args.manifest_output), "subset_size": manifest["subset_size"]}))
        return 0
    if args.decrypted_jsonl is None or args.dataset_output is None:
        raise ValueError("--decrypted-jsonl and --dataset-output are required unless --manifest-only is used")
    write_dataset(args.decrypted_jsonl, args.dataset_output, manifest, golds, evidence)
    print(json.dumps({"manifest": str(args.manifest_output), "dataset": str(args.dataset_output), "rows": manifest["subset_size"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
