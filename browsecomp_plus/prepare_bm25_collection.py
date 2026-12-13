#!/usr/bin/env python3
"""Convert the fixed BrowseComp-Plus corpus parquet shards for Pyserini indexing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-docs", type=int, default=100195)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required to convert the official corpus parquet files") from exc

    shards = sorted(args.corpus_dir.rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet files under {args.corpus_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    existing = list(args.output_dir.glob("*.jsonl"))
    if existing and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite {len(existing)} JSONL shards in {args.output_dir}")

    seen: set[str] = set()
    total = 0
    outputs: list[dict[str, object]] = []
    for shard_number, source in enumerate(shards):
        destination = args.output_dir / f"docs-{shard_number:05d}.jsonl"
        count = 0
        with destination.open("w", encoding="utf-8") as handle:
            parquet = pq.ParquetFile(source)
            required = {"docid", "text"}
            if not required.issubset(parquet.schema_arrow.names):
                raise ValueError(f"{source} is missing fields {sorted(required - set(parquet.schema_arrow.names))}")
            columns = [name for name in ("docid", "text", "url") if name in parquet.schema_arrow.names]
            for batch in parquet.iter_batches(batch_size=args.batch_size, columns=columns):
                for row in batch.to_pylist():
                    docid = str(row["docid"])
                    if not docid or docid in seen:
                        raise ValueError(f"Empty or duplicate docid: {docid!r}")
                    seen.add(docid)
                    record = {
                        "id": docid,
                        "contents": str(row["text"] or ""),
                        "url": str(row.get("url") or ""),
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
                    total += 1
        outputs.append({"source": str(source), "output": str(destination), "documents": count})

    if total != args.expected_docs:
        raise ValueError(f"Expected {args.expected_docs} corpus documents, found {total}")
    metadata = {
        "source_corpus": str(args.corpus_dir.resolve()),
        "expected_documents": args.expected_docs,
        "documents": total,
        "unique_docids": len(seen),
        "shards": outputs,
    }
    metadata_path = args.output_dir.parent / f"{args.output_dir.name}_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"documents": total, "output_dir": str(args.output_dir), "metadata": str(metadata_path)},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
