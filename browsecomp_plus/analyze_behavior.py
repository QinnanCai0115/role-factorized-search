#!/usr/bin/env python3
"""Qrel-grounded search-depth and retry analysis for BrowseComp-Plus traces."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from browsecomp_plus.official_grader import load_qrel_data  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--official-eval-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--qrel-evidence", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", default=["B", "D"])
    parser.add_argument("--baseline-config", default="B")
    parser.add_argument("--comparison-config", default="D")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            if raw.strip():
                yield json.loads(raw)


def depth_bin(search_count: int) -> str:
    if search_count == 0:
        return "0 searches"
    if search_count == 1:
        return "1 search"
    if search_count <= 3:
        return "2–3 searches"
    return ">=4 searches"


def ordered_search_docids(trace: dict[str, Any]) -> list[list[str]]:
    searches: list[list[str]] = []
    for policy_round in trace.get("policy_rounds") or []:
        for tool in policy_round.get("tool_trace") or []:
            response = tool.get("response") or {}
            ids: list[str] = []
            for doc in response.get("docs") or []:
                if not isinstance(doc, dict):
                    continue
                value = doc.get("doc_id") or doc.get("docid") or doc.get("id")
                if value is not None and str(value):
                    ids.append(str(value))
            searches.append(ids)
    return searches


def load_evals(path: Path) -> dict[str, bool]:
    output: dict[str, bool] = {}
    for file in path.glob("*_eval.json"):
        row = json.loads(file.read_text(encoding="utf-8"))
        qid = str(row.get("query_id") or "")
        if qid:
            output[qid] = row.get("judge_result", {}).get("correct") is True
    return output


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize_config(
    trace_path: Path,
    eval_path: Path,
    expected_ids: list[str],
    qrels: dict[str, list[str]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    traces = {str(row.get("uid") or ""): row for row in iter_jsonl(trace_path)}
    evals = load_evals(eval_path)
    expected = set(expected_ids)
    if set(traces) != expected or set(evals) != expected:
        raise ValueError(
            f"Coverage mismatch for {trace_path.parent.name}: traces={len(traces)}, evals={len(evals)}, expected={len(expected)}"
        )
    rows: dict[str, dict[str, Any]] = {}
    bins: dict[str, list[bool]] = {}
    retry_count = successful_retry_count = unnecessary_retry_count = 0
    for qid in expected_ids:
        searches = ordered_search_docids(traces[qid])
        relevant = set(qrels.get(qid, []))
        first = set(searches[0]) if searches else set()
        later = set(value for search in searches[1:] for value in search)
        retry = len(searches) > 1
        first_sufficient = bool(first & relevant)
        retry_added_new_relevant = bool((later - first) & relevant) if retry else False
        unnecessary_retry = retry and first_sufficient and not retry_added_new_relevant
        retry_count += int(retry)
        successful_retry_count += int(retry_added_new_relevant)
        unnecessary_retry_count += int(unnecessary_retry)
        bucket = depth_bin(len(searches))
        bins.setdefault(bucket, []).append(evals[qid])
        rows[qid] = {
            "search_count": len(searches),
            "depth_bin": bucket,
            "official_correct": evals[qid],
            "first_retrieval_sufficient": first_sufficient,
            "did_retry": retry,
            "retry_added_new_relevant_evidence": retry_added_new_relevant,
            "unnecessary_retry": unnecessary_retry,
        }
    summary = {
        "sample_count": len(expected_ids),
        "retry_rate": rate(retry_count, len(expected_ids)),
        "successful_retry_rate_among_retries": rate(successful_retry_count, retry_count),
        "unnecessary_retry_rate_among_retries": rate(unnecessary_retry_count, retry_count),
        "answer_recovery_after_retry": None,
        "answer_recovery_note": "Unavailable: traces do not contain independently judged pre-retry answers.",
        "by_search_depth": {
            bucket: {
                "count": len(values),
                "official_score_percent": 100.0 * statistics.fmean(values),
            }
            for bucket, values in bins.items()
        },
    }
    return summary, rows


def fmt_rate(value: float | None) -> str:
    return "N/A" if value is None else f"{100.0 * value:.2f}%"


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected_ids = [str(value) for value in manifest["query_ids"]]
    if args.limit is not None:
        expected_ids = expected_ids[: args.limit]
    qrels = load_qrel_data(args.qrel_evidence)
    summaries: dict[str, Any] = {}
    per_query: dict[str, dict[str, dict[str, Any]]] = {}
    for config in args.configs:
        summary, rows = summarize_config(
            args.trace_root / config / "orchestrator_traces.jsonl",
            args.official_eval_root / config,
            expected_ids,
            qrels,
        )
        summaries[config] = summary
        per_query[config] = rows

    if args.baseline_config not in per_query or args.comparison_config not in per_query:
        raise ValueError("Baseline and comparison configs must both be included in --configs")
    grouped_deltas: dict[str, list[float]] = {}
    for qid in expected_ids:
        baseline_row = per_query[args.baseline_config][qid]
        delta = float(per_query[args.comparison_config][qid]["official_correct"]) - float(
            baseline_row["official_correct"]
        )
        grouped_deltas.setdefault(baseline_row["depth_bin"], []).append(delta)
    comparison = {
        "definition": (
            f"{args.comparison_config}-{args.baseline_config} score difference grouped by "
            f"{args.baseline_config}'s observed search-depth bin"
        ),
        "by_baseline_depth": {
            bucket: {"count": len(values), "delta_points": 100.0 * statistics.fmean(values)}
            for bucket, values in grouped_deltas.items()
        },
    }
    result = {
        "benchmark": "BrowseComp-Plus",
        "subset_size": len(expected_ids),
        "configs": summaries,
        "executor_comparison": comparison,
        "definitions": {
            "first_retrieval_sufficient": "first retrieval returned at least one official evidence qrel document",
            "successful_retry": "a later retrieval added at least one new official evidence qrel document",
            "unnecessary_retry": "first retrieval hit evidence and later retrievals added no new evidence qrel document",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# BrowseComp-Plus executor behavior analysis",
        "",
        "| Config | Retry rate | Successful retry / retries | Unnecessary retry / retries |",
        "|---|---:|---:|---:|",
    ]
    for config in args.configs:
        item = summaries[config]
        lines.append(
            f"| {config} | {fmt_rate(item['retry_rate'])} | "
            f"{fmt_rate(item['successful_retry_rate_among_retries'])} | "
            f"{fmt_rate(item['unnecessary_retry_rate_among_retries'])} |"
        )
    lines.extend(["", "Answer recovery after retry is not reported because no independently judged pre-retry answer exists.", ""])
    args.table.parent.mkdir(parents=True, exist_ok=True)
    args.table.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"analysis": str(args.output), "table": str(args.table)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
