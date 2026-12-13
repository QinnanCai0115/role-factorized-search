#!/usr/bin/env python3
"""Export existing Main–Sub traces to the official BrowseComp-Plus run schema."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


FAILURES = {
    "MODEL_ERROR",
    "RETRIEVAL_ERROR",
    "TIMEOUT",
    "PARSER_ERROR",
    "CONTEXT_OVERFLOW",
    "EVAL_ERROR",
    "NORMAL_INCORRECT",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--final-answers", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-label", required=True)
    parser.add_argument("--config-snapshot", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            yield row


def index_unique(path: Path, key: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(path):
        value = str(row.get(key) or "")
        if not value:
            raise ValueError(f"{path}: row missing {key}")
        if value in output:
            raise ValueError(f"{path}: duplicate {key}={value}")
        output[value] = row
    return output


def tool_traces(trace: dict[str, Any]) -> Iterable[dict[str, Any]]:
    for policy_round in trace.get("policy_rounds") or []:
        if not isinstance(policy_round, dict):
            continue
        for tool in policy_round.get("tool_trace") or []:
            if isinstance(tool, dict):
                yield tool


def retrieved_docids(trace: dict[str, Any]) -> list[str]:
    docids: set[str] = set()
    for tool in tool_traces(trace):
        response = tool.get("response") or {}
        if not isinstance(response, dict):
            continue
        for doc in response.get("docs") or []:
            if not isinstance(doc, dict):
                continue
            docid = doc.get("doc_id") or doc.get("docid") or doc.get("id")
            if docid is not None and str(docid):
                docids.add(str(docid))
    return sorted(docids)


def has_retrieval_error(trace: dict[str, Any]) -> bool:
    for tool in tool_traces(trace):
        response = tool.get("response") or {}
        if isinstance(response, dict) and (response.get("status") == "error" or response.get("error")):
            return True
    return False


def classify_failure(trace: dict[str, Any], final: dict[str, Any], answer: str) -> str | None:
    error_text = " ".join(
        str(value or "")
        for value in (trace.get("error"), final.get("error"), final.get("qwen32b_final_answer_llm_judge_error"))
    ).lower()
    if "context" in error_text and any(term in error_text for term in ("overflow", "length", "maximum")):
        return "CONTEXT_OVERFLOW"
    if "timeout" in error_text or "timed out" in error_text:
        return "TIMEOUT"
    if has_retrieval_error(trace):
        return "RETRIEVAL_ERROR"
    if error_text.strip() and "judge disabled" not in error_text:
        return "MODEL_ERROR"
    if not answer.strip():
        return "PARSER_ERROR"
    return None


def numeric_usage(usage: dict[str, Any], key: str) -> int:
    aliases = {
        "input_tokens": ("input_tokens", "prompt_tokens"),
        "output_tokens": ("output_tokens", "completion_tokens"),
    }
    return int(next((usage.get(name) for name in aliases[key] if usage.get(name) is not None), 0) or 0)


def usage_by_stage(trace: dict[str, Any]) -> dict[str, dict[str, int]]:
    stages: dict[str, dict[str, int]] = {
        "backbone": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
        "policy": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
    }
    for call in trace.get("api_call_stats") or []:
        if not isinstance(call, dict):
            continue
        stage = str(call.get("stage") or "")
        if stage not in stages:
            continue
        usage = call.get("usage") or {}
        stages[stage]["input_tokens"] += numeric_usage(usage, "input_tokens")
        stages[stage]["output_tokens"] += numeric_usage(usage, "output_tokens")
        stages[stage]["calls"] += 1
    return stages


def finite_number(value: Any) -> float:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else 0.0
    except (TypeError, ValueError):
        return 0.0


def gold_answer(trace: dict[str, Any], final: dict[str, Any]) -> Any:
    targets = final.get("ground_truth_targets") or trace.get("ground_truth_targets") or []
    if isinstance(targets, list) and targets:
        return targets[0] if len(targets) == 1 else targets
    value = final.get("ground_truth", trace.get("ground_truth"))
    if isinstance(value, dict):
        for key in ("target", "answer", "answers", "ground_truth"):
            if key in value:
                return value[key]
    return value


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected_ids = [str(value) for value in manifest["query_ids"]]
    if args.limit is not None:
        expected_ids = expected_ids[: args.limit]
    traces = index_unique(args.traces, "uid")
    finals = index_unique(args.final_answers, "uid")

    missing_traces = sorted(set(expected_ids) - traces.keys())
    missing_finals = sorted(set(expected_ids) - finals.keys())
    unexpected_traces = sorted(traces.keys() - set(expected_ids))
    unexpected_finals = sorted(finals.keys() - set(expected_ids))
    if missing_traces or missing_finals or unexpected_traces or unexpected_finals:
        raise ValueError(
            "Coverage mismatch: "
            f"missing_traces={missing_traces[:10]}, missing_finals={missing_finals[:10]}, "
            f"unexpected_traces={unexpected_traces[:10]}, unexpected_finals={unexpected_finals[:10]}"
        )

    config_snapshot = None
    if args.config_snapshot:
        config_snapshot = json.loads(args.config_snapshot.read_text(encoding="utf-8"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    failure_counts: Counter[str] = Counter()
    for qid in expected_ids:
        trace = traces[qid]
        final = finals[qid]
        answer = str(final.get("qwen32b_final_answer") or "").strip()
        failure = classify_failure(trace, final, answer)
        if failure:
            failure_counts[failure] += 1
        tools = list(tool_traces(trace))
        usage = usage_by_stage(trace)
        final_usage = final.get("token_usage") or {}
        record = {
            "query_id": qid,
            "question": str(final.get("question") or trace.get("question") or ""),
            "gold_answer": gold_answer(trace, final),
            "final_answer": answer,
            "tool_call_counts": {"search": len(tools)},
            "status": "completed" if failure is None else "failed",
            "failure_type": failure,
            "retrieved_docids": retrieved_docids(trace),
            "result": [{"type": "output_text", "output": answer}],
            "metadata": {
                "config_label": args.config_label,
                "model": args.config_label,
                "model_pair": trace.get("model_pair"),
                "fixed_answer_generator": "Qwen3-32B",
                "source_index": trace.get("source_index"),
                "trajectory_file": str(args.traces.resolve()),
                "config_snapshot": config_snapshot,
            },
            "efficiency": {
                "main_input_tokens": usage["backbone"]["input_tokens"],
                "main_output_tokens": usage["backbone"]["output_tokens"],
                "sub_input_tokens": usage["policy"]["input_tokens"],
                "sub_output_tokens": usage["policy"]["output_tokens"],
                "total_sub_agent_tokens": usage["policy"]["input_tokens"] + usage["policy"]["output_tokens"],
                "answer_generator_input_tokens": numeric_usage(final_usage, "input_tokens"),
                "answer_generator_output_tokens": numeric_usage(final_usage, "output_tokens"),
                "delegation_calls": int(trace.get("policy_round_count") or 0),
                "search_calls": len(tools),
                "executor_turns": sum(
                    len(round_.get("assistant_message_trace") or [])
                    for round_ in trace.get("policy_rounds") or []
                    if isinstance(round_, dict)
                ),
                "wall_clock_latency_seconds": finite_number(trace.get("elapsed_seconds")) + finite_number(final.get("elapsed_seconds")),
            },
        }
        output_path = args.output_dir / f"{qid}.json"
        if output_path.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {output_path}; pass --overwrite")
        output_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "config_label": args.config_label,
        "expected": len(expected_ids),
        "exported": len(expected_ids),
        "failure_counts": dict(sorted(failure_counts.items())),
        "valid_for_official_evaluation": sum(failure_counts.values()) == 0,
    }
    (args.output_dir / "export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
