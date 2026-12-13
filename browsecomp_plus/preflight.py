#!/usr/bin/env python3
"""Fail-fast readiness check before a BrowseComp-Plus model run."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MODULES = ("fastapi", "pyserini", "transformers", "uvicorn")
OFFICIAL_COMMIT = "046949032b0328319cc9a02663a759ec601d9402"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, default=PROJECT_ROOT / "browsecomp_plus/configs/experiment_matrix.json")
    parser.add_argument("--phase", type=int, choices=(1, 2), default=1)
    parser.add_argument("--skip-services", action="store_true")
    return parser.parse_args()


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def jsonl_ids(path: Path) -> list[str]:
    ids: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            qid = str(row.get("query_id") or row.get("uid") or "")
            if not qid:
                raise ValueError(f"{path}:{line_number}: missing query_id/uid")
            ids.append(qid)
    return ids


def get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=5) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        return json.loads(response.read().decode("utf-8"))


def java_major() -> int | None:
    try:
        result = subprocess.run(["java", "-version"], text=True, capture_output=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    match = re.search(r'version "([0-9]+)(?:\.([0-9]+))?', result.stderr + result.stdout)
    if not match:
        return None
    first = int(match.group(1))
    return int(match.group(2)) if first == 1 and match.group(2) else first


def add(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"check": name, "passed": bool(passed), "detail": detail})


def main() -> int:
    args = parse_args()
    matrix = json.loads(args.matrix.resolve().read_text(encoding="utf-8"))
    manifest_path = project_path(matrix["subset_manifest"])
    dataset_path = project_path(matrix["dataset_file"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_ids = [str(value) for value in manifest["query_ids"]]
    checks: list[dict[str, Any]] = []

    add(checks, "manifest_size", len(expected_ids) == 200 and len(set(expected_ids)) == 200, f"{len(expected_ids)} unique IDs")
    if dataset_path.is_file():
        actual_ids = jsonl_ids(dataset_path)
        add(checks, "prepared_dataset", actual_ids == expected_ids, f"{len(actual_ids)} rows; order matches={actual_ids == expected_ids}")
    else:
        add(checks, "prepared_dataset", False, f"missing {dataset_path}")

    official_root = PROJECT_ROOT / "external/BrowseComp-Plus"
    qrel_golds = official_root / "topics-qrels/qrel_golds.txt"
    qrel_evidence = official_root / "topics-qrels/qrel_evidence.txt"
    index_path = project_path(matrix["retrieval"].get("index_path", "runtime/indexes/bm25"))
    add(checks, "official_qrels", qrel_golds.is_file() and qrel_evidence.is_file(), str(official_root / "topics-qrels"))
    add(checks, "official_bm25_index", index_path.is_dir(), str(index_path))
    try:
        commit = subprocess.run(
            ["git", "-C", str(official_root), "rev-parse", "HEAD"],
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = "unavailable"
    add(checks, "official_code_commit", commit == OFFICIAL_COMMIT, commit)

    major = java_major()
    add(checks, "java_21", major is not None and major >= 21, f"major={major}")
    for module in REQUIRED_MODULES:
        add(checks, f"python_module:{module}", importlib.util.find_spec(module) is not None, module)

    if not args.skip_services:
        selected_arms = [value for value in matrix["configs"].values() if int(value["phase"]) == args.phase]
        model_keys = {arm["delegator"] for arm in selected_arms} | {arm["executor"] for arm in selected_arms}
        model_keys.add("fixed_answer_generator")
        endpoints = {
            (
                matrix["models"][key]["api_url"].rstrip("/"),
                matrix["models"][key]["model"],
                str(matrix["models"][key].get("env_file") or ""),
            )
            for key in model_keys
        }
        for endpoint, model, env_file in sorted(endpoints):
            host = (urlparse(endpoint).hostname or "").lower()
            if host not in {"127.0.0.1", "localhost", "::1"}:
                credential_path = project_path(env_file) if env_file else None
                present = credential_path is not None and credential_path.is_file()
                add(
                    checks,
                    f"remote_credentials:{model}",
                    present,
                    f"credential file present={present}; endpoint={endpoint}",
                )
                continue
            try:
                payload = get_json(endpoint + "/models")
                served = {str(item.get("id")) for item in payload.get("data", []) if isinstance(item, dict)}
                add(checks, f"model_service:{model}", model in served, f"{endpoint}; served={sorted(served)}")
            except Exception as exc:
                add(checks, f"model_service:{model}", False, f"{endpoint}; {type(exc).__name__}: {exc}")
        health_url = str(matrix["retrieval"]["url"]).rsplit("/", 1)[0] + "/health"
        try:
            health = get_json(health_url)
            add(checks, "retrieval_service", health.get("status") == "ok", f"{health_url}; {health}")
        except Exception as exc:
            add(checks, "retrieval_service", False, f"{health_url}; {type(exc).__name__}: {exc}")

    passed = all(item["passed"] for item in checks)
    print(json.dumps({"ready": passed, "phase": args.phase, "checks": checks}, ensure_ascii=False, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
