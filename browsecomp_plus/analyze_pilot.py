#!/usr/bin/env python3
"""Summarize small BrowseComp-Plus strategy pilots without an LLM judge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieved_docids(row: dict[str, Any]) -> list[str]:
    docids: list[str] = []
    for policy_round in row.get("policy_rounds") or []:
        for tool in policy_round.get("tool_trace") or []:
            response = tool.get("response") or {}
            for doc in response.get("docs") or []:
                if doc.get("doc_id") is not None:
                    docids.append(str(doc["doc_id"]))
    return docids


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--final-answers", type=Path)
    parser.add_argument("--max-queries-per-round", type=int)
    args = parser.parse_args()

    traces = read_jsonl(args.traces)
    dataset = {str(row["uid"]): row for row in read_jsonl(args.dataset)}
    finals = (
        {str(row["uid"]): row for row in read_jsonl(args.final_answers)}
        if args.final_answers and args.final_answers.exists()
        else {}
    )

    rows: list[dict[str, Any]] = []
    for trace in traces:
        uid = str(trace["uid"])
        datum = dataset[uid]
        retrieved = retrieved_docids(trace)
        unique = set(retrieved)
        gold = {str(value) for value in datum.get("gold_docids") or []}
        evidence = {str(value) for value in datum.get("evidence_docids") or []}
        backbone_steps = [
            item
            for item in trace.get("orchestrator_chain") or []
            if item.get("stage") == "backbone_output"
        ]
        search_steps = [step for step in backbone_steps if step.get("search_query_count")]
        cap_hits = sum(
            int(step.get("search_query_count") == args.max_queries_per_round)
            for step in search_steps
            if args.max_queries_per_round is not None
        )
        final = finals.get(uid, {})
        rows.append(
            {
                "uid": uid,
                "em": float(trace.get("final_em") or 0.0),
                "answer_em": float(final.get("qwen32b_final_em") or 0.0) if final else None,
                "gold_recall": len(unique & gold) / len(gold) if gold else 0.0,
                "evidence_recall": len(unique & evidence) / len(evidence) if evidence else 0.0,
                "gold_any": float(bool(unique & gold)),
                "retrieved_docs": len(retrieved),
                "unique_docs": len(unique),
                "duplicate_fraction": 1.0 - len(unique) / len(retrieved) if retrieved else 0.0,
                "subtasks": int(trace.get("policy_round_count") or 0),
                "backbone_calls": len(backbone_steps),
                "search_rounds": len(search_steps),
                "cap_hits": cap_hits,
                "errors": sum(bool(item.get("error")) for item in trace.get("policy_rounds") or []),
                "elapsed_seconds": float(trace.get("elapsed_seconds") or 0.0),
            }
        )

    numeric = [key for key in rows[0] if key != "uid" and rows[0][key] is not None] if rows else []
    summary = {"sample_count": len(rows)}
    for key in numeric:
        summary[f"{key}_mean"] = mean(float(row[key]) for row in rows if row[key] is not None)
    summary["per_sample"] = rows
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
