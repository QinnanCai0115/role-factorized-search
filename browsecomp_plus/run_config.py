#!/usr/bin/env python3
"""Run one controlled BrowseComp-Plus arm through the existing Main–Sub pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from urllib.parse import urlparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROLLOUT_SCRIPT = PROJECT_ROOT / "scripts/examples/search_r1_like/run_generate_sft_rollout_val900_api_policy.sh"
ANSWER_SCRIPT = PROJECT_ROOT / "scripts/examples/search_r1_like/rerun_final_backbone_with_qwen32b.py"
EXPORT_SCRIPT = PROJECT_ROOT / "browsecomp_plus/export_official_runs.py"
VERSIONED_CODE_FILES = (
    PROJECT_ROOT / "verl/utils/two_stage_prompts.py",
    PROJECT_ROOT / "scripts/examples/search_r1_like/generate_sft_rollout.py",
    ANSWER_SCRIPT,
    PROJECT_ROOT / "browsecomp_plus/bm25_server.py",
    PROJECT_ROOT / "browsecomp_plus/dense_server.py",
    PROJECT_ROOT / "browsecomp_plus/official_grader.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=list("ABCDEFGH"), required=True)
    parser.add_argument("--matrix", type=Path, default=PROJECT_ROOT / "browsecomp_plus/configs/experiment_matrix.json")
    parser.add_argument("--stage", choices=("rollout", "answer", "export", "all"), default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--bash", default="bash")
    parser.add_argument("--skip-endpoint-check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite-export", action="store_true")
    return parser.parse_args()


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, capture_output=True, check=True
    )
    return result.stdout.strip()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_command(command: list[str]) -> None:
    print("COMMAND " + " ".join(json.dumps(part) for part in command))


def run(command: list[str], *, env: dict[str, str] | None, dry_run: bool) -> None:
    print_command(command)
    if not dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


def check_url(url: str, label: str) -> None:
    with urllib.request.urlopen(url, timeout=10) as response:
        if response.status != 200:
            raise RuntimeError(f"{label} returned HTTP {response.status}: {url}")


def is_local_url(url: str) -> bool:
    return (urlparse(url).hostname or "").lower() in {"127.0.0.1", "localhost", "::1"}


def main() -> int:
    args = parse_args()
    matrix_path = args.matrix.resolve()
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    arm = matrix["configs"][args.config]
    delegator = matrix["models"][arm["delegator"]]
    executor = matrix["models"][arm["executor"]]
    answer_generator = matrix["models"]["fixed_answer_generator"]
    budget = matrix["budget"]
    decoding = matrix["decoding"]
    retrieval = matrix["retrieval"]

    dataset = resolve_project_path(matrix["dataset_file"])
    manifest = resolve_project_path(matrix["subset_manifest"])
    output_root = resolve_project_path(matrix["output_root"])
    trace_dir = output_root / "trajectories" / args.config
    raw_prediction_dir = output_root / "predictions_raw" / args.config
    official_prediction_dir = output_root / "predictions" / args.config
    config_dir = output_root / "configs"
    copied_manifest = output_root / "manifest" / manifest.name
    trace_path = trace_dir / "orchestrator_traces.jsonl"
    final_path = raw_prediction_dir / "qwen32_final.jsonl"
    final_summary = raw_prediction_dir / "summary.json"
    snapshot_path = config_dir / f"{args.config}.json"

    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    if args.stage in ("rollout", "all") and not dataset.is_file() and not args.dry_run:
        raise FileNotFoundError(
            f"Prepared plaintext dataset not found: {dataset}. Run browsecomp_plus/prepare_dataset.py first."
        )
    subset_size = int(json.loads(manifest.read_text(encoding="utf-8"))["subset_size"])
    limit = subset_size if args.limit is None else int(args.limit)
    offset = int(args.offset)
    if offset < 0 or offset >= subset_size:
        raise ValueError(f"--offset must be within [0, {subset_size - 1}]")
    if limit <= 0 or offset + limit > subset_size:
        raise ValueError(f"--offset + --limit must not exceed {subset_size}")

    invocation_time = datetime.now(timezone.utc).isoformat()
    snapshot = {
        "schema_version": 1,
        "config_label": args.config,
        "arm": arm,
        "delegator": delegator,
        "executor": executor,
        "fixed_answer_generator": answer_generator,
        "retrieval": retrieval,
        "budget": budget,
        "decoding": decoding,
        "sample_limit": limit,
        "sample_offset": offset,
        "subset_manifest": str(manifest),
        "subset_manifest_sha256": sha256_file(manifest),
        "matrix": str(matrix_path),
        "matrix_sha256": sha256_file(matrix_path),
        "prompt_version": {
            "path": str((PROJECT_ROOT / "verl/utils/two_stage_prompts.py").relative_to(PROJECT_ROOT)),
            "sha256": sha256_file(PROJECT_ROOT / "verl/utils/two_stage_prompts.py"),
        },
        "code_sha256": {
            str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in VERSIONED_CODE_FILES
        },
        "git_commit": git_commit(),
        "created_at_utc": invocation_time,
    }

    if args.dry_run:
        print(json.dumps(snapshot, ensure_ascii=False, indent=2))
    else:
        for directory in (
            output_root / "manifest",
            config_dir,
            trace_dir,
            raw_prediction_dir,
            official_prediction_dir,
            output_root / "metrics",
            output_root / "bootstrap",
            output_root / "logs",
            output_root / "tables",
        ):
            directory.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest, copied_manifest)
        snapshot_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        append_jsonl(
            output_root / "logs" / "run_events.jsonl",
            {
                "event": "run_config_invocation",
                "config_label": args.config,
                "stage": args.stage,
                "sample_limit": limit,
                "sample_offset": offset,
                "workers": args.workers,
                "matrix_sha256": snapshot["matrix_sha256"],
                "subset_manifest_sha256": snapshot["subset_manifest_sha256"],
                "git_commit": snapshot["git_commit"],
                "created_at_utc": invocation_time,
            },
        )

    if not args.skip_endpoint_check and not args.dry_run and args.stage in ("rollout", "all"):
        if is_local_url(str(delegator["api_url"])):
            check_url(str(delegator["api_url"]).rstrip("/") + "/models", "delegator endpoint")
        if executor["api_url"] != delegator["api_url"] and is_local_url(str(executor["api_url"])):
            check_url(str(executor["api_url"]).rstrip("/") + "/models", "executor endpoint")
        check_url(str(retrieval["url"]).rsplit("/", 1)[0] + "/health", "retrieval endpoint")
    if not args.skip_endpoint_check and not args.dry_run and args.stage in ("answer", "all"):
        if is_local_url(str(answer_generator["api_url"])):
            check_url(str(answer_generator["api_url"]).rstrip("/") + "/models", "answer-generator endpoint")

    if args.stage in ("rollout", "all"):
        env = os.environ.copy()
        env.update(
            {
                "INPUT": str(dataset),
                "OUTPUT_ROOT": str(output_root / "trajectories"),
                "RUN_NAME": args.config,
                "OUT_DIR": str(trace_dir),
                "BACKBONE_ENV_FILE": str(delegator.get("env_file") or ""),
                "BACKBONE_API_KEY_ENV_VAR": str(delegator.get("api_key_env_var") or "BACKBONE_API_KEY"),
                "BACKBONE_API_URL": str(delegator["api_url"]),
                "BACKBONE_MODEL": str(delegator["model"]),
                "POLICY_ENV_FILE": str(executor.get("env_file") or ""),
                "POLICY_API_KEY_ENV_VAR": str(executor.get("api_key_env_var") or "POLICY_API_KEY"),
                "POLICY_API_URL": str(executor["api_url"]),
                "POLICY_MODEL": str(executor["model"]),
                "POLICY_ENABLE_THINKING": "true" if executor.get("enable_thinking") else "false",
                "POLICY_THINKING_FIELD": str(executor.get("thinking_field") or "thinking"),
                "POLICY_EXTRA_BODY_JSON": json.dumps(executor.get("extra_body") or {}),
                "POLICY_PRESERVE_REASONING_CONTENT": (
                    "true" if executor.get("preserve_reasoning_content") else "false"
                ),
                "RUN_BACKBONE_JUDGE": "false",
                "VAL_MAX_SAMPLES": str(limit),
                "VAL_OFFSET": str(offset),
                "NUM_WORKERS": str(args.workers),
                "MAX_ORCHESTRATOR_ROUNDS": str(budget["main_max_rounds"]),
                "MAX_ASSISTANT_TURNS": str(budget["sub_max_turns"]),
                "MAX_BACKBONE_SEARCH_QUERIES": str(budget["max_delegated_queries_per_round"]),
                "MAX_PARALLEL_POLICY_QUERIES": str(budget["max_delegated_queries_per_round"]),
                "MAX_PARALLEL_CALLS": str(budget["max_parallel_search_calls_per_turn"]),
                "RETRIEVAL_URL": str(retrieval["url"]),
                "RETRIEVAL_SNIPPET_MAX_CHARS": str(int(retrieval.get("snippet_max_tokens", 0)) * 4),
                "TOPK": str(retrieval["search_top_k"]),
                "POLICY_TEMPERATURE": str(decoding["executor_temperature"]),
                "BACKBONE_TEMPERATURE": str(decoding["delegator_temperature"]),
                "BACKBONE_EXTRA_BODY_JSON": json.dumps(delegator.get("extra_body") or {}),
                "POLICY_MAX_TOKENS": str(budget["executor_max_tokens"]),
                "BACKBONE_MAX_TOKENS": str(budget["delegator_max_tokens"]),
                "TWO_STAGE_PROMPT_PROFILE": str(matrix.get("prompt_profile") or "multihop_atomic"),
                "API_TIMEOUT": str(max(int(delegator.get("api_timeout", 180)), int(executor.get("api_timeout", 180)))),
                "RESUME": "true",
                "PYTHON_BIN": args.python,
            }
        )
        run([args.bash, str(ROLLOUT_SCRIPT)], env=env, dry_run=args.dry_run)

    if args.stage in ("answer", "all"):
        command = [
            args.python,
            str(ANSWER_SCRIPT),
            "--input",
            str(trace_path),
            "--output",
            str(final_path),
            "--summary",
            str(final_summary),
            "--api-url",
            str(answer_generator["api_url"]),
            "--model",
            str(answer_generator["model"]),
            "--env-file",
            str(answer_generator.get("env_file") or ""),
            "--api-key-env-var",
            str(answer_generator.get("api_key_env_var") or "ANSWER_API_KEY"),
            "--extra-body-json",
            json.dumps(answer_generator.get("extra_body") or {}),
            "--temperature",
            str(decoding["answer_generator_temperature"]),
            "--max-tokens",
            str(budget["answer_generator_max_tokens"]),
            "--num-workers",
            str(args.workers),
            "--limit",
            str(limit),
            "--no-run-judge",
        ]
        run(command, env=None, dry_run=args.dry_run)

    if args.stage in ("export", "all"):
        command = [
            args.python,
            str(EXPORT_SCRIPT),
            "--traces",
            str(trace_path),
            "--final-answers",
            str(final_path),
            "--manifest",
            str(manifest),
            "--output-dir",
            str(official_prediction_dir),
            "--config-label",
            args.config,
            "--config-snapshot",
            str(snapshot_path),
            "--limit",
            str(limit),
            "--offset",
            str(offset),
        ]
        if args.overwrite_export:
            command.append("--overwrite")
        run(command, env=None, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
