#!/usr/bin/env python3
"""Aggregate official BrowseComp-Plus judgments with efficiency/failure logs."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--official-eval-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--configs", nargs="+", default=list("ABCD"))
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def normalize_answer(text: Any) -> str:
    value = str(text or "").lower()
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def load_prediction_dir(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for file in path.glob("*.json"):
        row = json.loads(file.read_text(encoding="utf-8"))
        qid = str(row.get("query_id") or "")
        if not qid:
            continue
        if qid in rows:
            raise ValueError(f"Duplicate prediction query_id={qid} in {path}")
        rows[qid] = row
    return rows


def load_official_evals(root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for file in root.rglob("*_eval.json"):
        row = json.loads(file.read_text(encoding="utf-8"))
        qid = str(row.get("query_id") or "")
        source_path = Path(str(row.get("json_path") or ""))
        config = source_path.parent.name
        if not qid or not config:
            continue
        if qid in grouped[config]:
            raise ValueError(f"Duplicate official evaluation config={config}, query_id={qid}")
        grouped[config][qid] = row
    return dict(grouped)


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def fmt(value: float | None, digits: int = 2) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected_ids = [str(value) for value in manifest["query_ids"]]
    if args.limit is not None:
        expected_ids = expected_ids[: args.limit]
    expected = set(expected_ids)
    official = load_official_evals(args.official_eval_root)
    summaries: dict[str, Any] = {}

    for config in args.configs:
        predictions = load_prediction_dir(args.prediction_root / config)
        evals = official.get(config, {})
        if set(predictions) != expected:
            raise ValueError(f"Prediction coverage mismatch for {config}: {len(predictions)} vs {len(expected)}")
        if set(evals) != expected:
            raise ValueError(f"Official-eval coverage mismatch for {config}: {len(evals)} vs {len(expected)}")

        correct: list[float] = []
        ems: list[float] = []
        recalls: list[float] = []
        gold_recalls: list[float] = []
        search_calls: list[float] = []
        sub_tokens: list[float] = []
        latencies: list[float] = []
        failures: Counter[str] = Counter()
        per_query: dict[str, Any] = {}
        for qid in expected_ids:
            prediction = predictions[qid]
            evaluation = evals[qid]
            judge_result = evaluation.get("judge_result") or {}
            judge_correct = judge_result.get("correct") is True and not judge_result.get("parse_error", False)
            score = float(judge_correct)
            response = str(evaluation.get("response") or "")
            gold = str(evaluation.get("correct_answer") or "")
            em = float(normalize_answer(response) == normalize_answer(gold))
            retrieval = evaluation.get("retrieval", {})
            recall_value = retrieval.get("evidence_recall", retrieval.get("recall"))
            gold_recall_value = retrieval.get("gold_recall")
            efficiency = prediction.get("efficiency") or {}
            failure = prediction.get("failure_type")
            if failure:
                failures[str(failure)] += 1
            elif judge_result.get("parse_error", False) or judge_result.get("correct") is None:
                failure = "EVAL_ERROR"
                failures[failure] += 1
            elif not judge_correct:
                failure = "NORMAL_INCORRECT"
                failures[failure] += 1
            correct.append(score)
            ems.append(em)
            if isinstance(recall_value, (int, float)):
                recalls.append(float(recall_value))
            if isinstance(gold_recall_value, (int, float)):
                gold_recalls.append(float(gold_recall_value))
            search_calls.append(float(efficiency.get("search_calls") or 0))
            sub_tokens.append(float(efficiency.get("total_sub_agent_tokens") or 0))
            latencies.append(float(efficiency.get("wall_clock_latency_seconds") or 0))
            per_query[qid] = {
                "official_correct": bool(judge_correct),
                "em": bool(em),
                "retrieval_recall": recall_value,
                "gold_retrieval_recall": gold_recall_value,
                "failure_type": failure,
            }

        summaries[config] = {
            "sample_count": len(expected_ids),
            "official_score_percent": 100.0 * statistics.fmean(correct),
            "normalized_em_percent": 100.0 * statistics.fmean(ems),
            "official_evidence_recall_percent": 100.0 * statistics.fmean(recalls) if recalls else None,
            "gold_document_recall_percent": 100.0 * statistics.fmean(gold_recalls) if gold_recalls else None,
            "mean_search_calls": mean(search_calls),
            "mean_sub_tokens": mean(sub_tokens),
            "mean_latency_seconds": mean(latencies),
            "p50_latency_seconds": percentile(latencies, 0.50),
            "p95_latency_seconds": percentile(latencies, 0.95),
            "failure_counts": dict(sorted(failures.items())),
            "per_query": per_query,
        }

    result = {
        "benchmark": "BrowseComp-Plus",
        "subset_size": len(expected_ids),
        "primary_metric": "official Qwen3-32B judge accuracy",
        "configs": summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# BrowseComp-Plus-{len(expected_ids)} results",
        "",
        "| Config | Score | EM | Evidence Recall | Gold Recall | Search Calls | Sub Tokens | Latency mean | Latency p50 | Latency p95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for config in args.configs:
        item = summaries[config]
        lines.append(
            f"| {config} | {fmt(item['official_score_percent'])} | {fmt(item['normalized_em_percent'])} | "
            f"{fmt(item['official_evidence_recall_percent'])} | {fmt(item['gold_document_recall_percent'])} | "
            f"{fmt(item['mean_search_calls'])} | "
            f"{fmt(item['mean_sub_tokens'])} | {fmt(item['mean_latency_seconds'])} | "
            f"{fmt(item['p50_latency_seconds'])} | {fmt(item['p95_latency_seconds'])} |"
        )
    lines.extend(["", "## Failure statistics", ""])
    for config in args.configs:
        lines.append(f"- {config}: `{json.dumps(summaries[config]['failure_counts'], sort_keys=True)}`")
    args.table.parent.mkdir(parents=True, exist_ok=True)
    args.table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"metrics": str(args.output), "table": str(args.table)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
