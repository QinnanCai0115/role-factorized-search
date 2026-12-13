#!/usr/bin/env python3
"""Run the official BrowseComp-Plus Qwen3-32B judge through an API endpoint.

The grader template and response parser are a dependency-light, byte-matched
copy from the pinned official repository. Only the vLLM transport is replaced
with a resumable OpenAI-compatible API client so the existing Qwen3-32B service
can be reused.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from browsecomp_plus.official_grader import (  # noqa: E402
    citation_metrics,
    create_judge_prompt,
    extract_citations_from_response,
    load_ground_truth,
    load_qrel_data,
    parse_judge_response,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--qrel-evidence", type=Path, required=True)
    parser.add_argument("--qrel-golds", type=Path, required=True)
    parser.add_argument("--api-url", default="http://127.0.0.1:18100/v1")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--api-key-env", default="BACKBONE_API_KEY")
    parser.add_argument("--model", default="Qwen3-32B")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def request_judge(prompt: str, args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_error: Exception | None = None
    for attempt in range(1, args.max_retries + 1):
        headers = {"Content-Type": "application/json"}
        if args.api_key:
            headers["Authorization"] = f"Bearer {args.api_key}"
        request = urllib.request.Request(
            args.api_url.rstrip("/") + "/chat/completions", data=data, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
            return str(raw["choices"][0]["message"]["content"] or ""), raw.get("usage") or {}
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, ValueError) as exc:
            last_error = exc
            if attempt < args.max_retries:
                time.sleep(min(30.0, 2 ** (attempt - 1) + random.random()))
    raise RuntimeError(f"Judge request failed after {args.max_retries} attempts: {last_error}")


def load_run_files(path: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    output: dict[str, tuple[Path, dict[str, Any]]] = {}
    for file in path.glob("*.json"):
        row = json.loads(file.read_text(encoding="utf-8"))
        qid = str(row.get("query_id") or "")
        if not qid:
            continue
        if qid in output:
            raise ValueError(f"Duplicate query_id={qid} in {path}")
        output[qid] = (file, row)
    if not output:
        raise ValueError(f"No official-format run records in {path}")
    return output


def main() -> int:
    args = parse_args()
    import os

    args.api_key = args.api_key or os.environ.get(args.api_key_env, "")
    ground_truth = load_ground_truth(args.ground_truth)
    evidence_qrels = load_qrel_data(args.qrel_evidence)
    gold_qrels = load_qrel_data(args.qrel_golds)
    runs = load_run_files(args.input_dir)
    unknown = sorted(set(runs) - set(ground_truth))
    if unknown:
        raise ValueError(f"Run contains query IDs absent from official ground truth: {unknown[:10]}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    pending: list[tuple[str, Path, dict[str, Any]]] = []
    for qid, (source_path, run) in runs.items():
        output_path = args.output_dir / f"{qid}_eval.json"
        if output_path.exists() and not args.force:
            results[qid] = json.loads(output_path.read_text(encoding="utf-8"))
            continue
        pending.append((qid, source_path, run))

    lock = threading.Lock()

    def evaluate(item: tuple[str, Path, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        qid, source_path, run = item
        gt = ground_truth[qid]
        response_text = ""
        outputs = run.get("result") or []
        if outputs and isinstance(outputs[-1], dict) and outputs[-1].get("type") == "output_text":
            response_text = str(outputs[-1].get("output") or "")
        retrieved = {str(value) for value in run.get("retrieved_docids") or []}
        relevant_evidence = {str(value) for value in evidence_qrels.get(qid, [])}
        relevant_golds = {str(value) for value in gold_qrels.get(qid, [])}
        evidence_recall = len(retrieved & relevant_evidence) / len(relevant_evidence) if relevant_evidence else None
        gold_recall = len(retrieved & relevant_golds) / len(relevant_golds) if relevant_golds else None
        completed = run.get("status") == "completed" and bool(response_text.strip())
        judge_prompt = create_judge_prompt(gt["question"], response_text, gt["answer"])
        judge_text = ""
        usage: dict[str, Any] = {}
        error = None
        if completed:
            try:
                judge_text, usage = request_judge(judge_prompt, args)
                judge_result = parse_judge_response(judge_text)
                if judge_result.get("parse_error"):
                    error = "official judge response parse failure"
            except Exception as exc:
                judge_result = {"correct": None, "parse_error": True}
                error = f"{type(exc).__name__}: {exc}"
        else:
            judge_result = {"correct": None, "parse_error": True}
            error = f"run incomplete: {run.get('failure_type') or run.get('status')}"
        cited_docids = extract_citations_from_response(response_text)
        result = {
            "json_path": str(source_path.resolve()),
            "query_id": qid,
            "question": gt["question"],
            "response": response_text,
            "correct_answer": gt["answer"],
            "is_completed": completed,
            "judge_prompt": judge_prompt,
            "judge_response": judge_text,
            "judge_result": judge_result,
            "judge_error": error,
            "tool_call_counts": run.get("tool_call_counts") or {},
            "citations": {
                "cited_docids": cited_docids,
                "metrics": citation_metrics(cited_docids, sorted(relevant_evidence)),
            },
            "retrieval": {
                "retrieved_docids": sorted(retrieved),
                "recall": evidence_recall,
                "evidence_recall": evidence_recall,
                "gold_recall": gold_recall,
            },
            "model_info": {
                "judge_model": args.model,
                "official_prompt_and_parser": True,
                "transport": "OpenAI-compatible API",
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "max_output_tokens": args.max_tokens,
                "usage": usage,
            },
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        return qid, result

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate, item) for item in pending]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            qid, result = future.result()
            with lock:
                (args.output_dir / f"{qid}_eval.json").write_text(
                    json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                results[qid] = result
            if index % 10 == 0 or index == len(futures):
                print(json.dumps({"finished": index, "pending_total": len(futures)}))

    if set(results) != set(runs):
        raise ValueError(f"Evaluation coverage mismatch: results={len(results)}, runs={len(runs)}")
    correct = sum(1 for row in results.values() if row.get("judge_result", {}).get("correct") is True)
    recalls = [row["retrieval"]["evidence_recall"] for row in results.values() if row["retrieval"]["evidence_recall"] is not None]
    gold_recalls = [row["retrieval"]["gold_recall"] for row in results.values() if row["retrieval"]["gold_recall"] is not None]
    eval_errors = sum(1 for row in results.values() if row.get("judge_result", {}).get("parse_error", False))
    tool_totals: defaultdict[str, int] = defaultdict(int)
    for row in results.values():
        for name, count in (row.get("tool_call_counts") or {}).items():
            tool_totals[str(name)] += int(count)
    summary = {
        "LLM": next(iter(runs.values()))[1].get("metadata", {}).get("model", "unknown"),
        "Accuracy (%)": round(100.0 * correct / len(results), 2),
        "Recall (%)": round(100.0 * sum(recalls) / len(recalls), 2) if recalls else None,
        "Gold Recall (%)": round(100.0 * sum(gold_recalls) / len(gold_recalls), 2) if gold_recalls else None,
        "avg_tool_stats": {name: count / len(results) for name, count in tool_totals.items()},
        "eval_error_count": eval_errors,
        "judge_model": args.model,
        "official_prompt_and_parser": True,
        "transport": "OpenAI-compatible API",
        "Evaluation Date": datetime.now(timezone.utc).date().isoformat(),
        "per_query_metrics": [
            {
                "query_id": qid,
                "correct": results[qid].get("judge_result", {}).get("correct") is True,
                "recall": (
                    round(100.0 * results[qid]["retrieval"]["recall"], 2)
                    if results[qid]["retrieval"]["recall"] is not None
                    else None
                ),
            }
            for qid in sorted(results)
        ],
    }
    (args.output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if eval_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
