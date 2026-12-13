#!/usr/bin/env python3
"""Probe one full BrowseComp delegator request without printing credentials."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]


def load_env(path: Path) -> None:
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip().strip("'\"")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offset", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--thinking-budget", type=int, default=0)
    parser.add_argument("--role", choices=("delegator", "executor", "executor_final"), default="delegator")
    args = parser.parse_args()
    load_env(ROOT / ".secrets/qwen235.env")

    prompt_path = ROOT / "verl/utils/two_stage_prompts.py"
    spec = importlib.util.spec_from_file_location("two_stage_prompts_probe", prompt_path)
    assert spec and spec.loader
    prompts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prompts)

    datum = json.loads((ROOT / "data/browsecomp_plus/bcplus_200.jsonl").read_text(encoding="utf-8").splitlines()[args.offset])
    if args.role == "delegator":
        messages = prompts.build_initial_backbone_messages(datum["question"])
    else:
        task = (
            "Identify magazines first published between 1960 and 1986 that were the only ones "
            "of their genre in their country until a specific year and were later relaunched "
            "under a new name incorporating the original name."
        )
        messages = [
            {"role": "system", "content": prompts.POLICY_SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        if args.role == "executor_final":
            query = "magazines first published 1960-1986 only genre country relaunched new name original"
            retrieval = requests.post(
                "http://127.0.0.1:8768/search", json={"query_list": [query], "k": 3}, timeout=180
            ).json()
            docs = retrieval
            if isinstance(docs, list) and docs and isinstance(docs[0], list):
                docs = docs[0]
            messages.extend(
                [
                    {"role": "assistant", "content": f"<search>{query}</search>"},
                    {
                        "role": "tool",
                        "name": "search_subagent",
                        "content": json.dumps({"query": query, "status": "success", "docs": docs}, ensure_ascii=False)[:12000],
                    },
                    prompts.build_final_policy_turn_message(),
                ]
            )
    payload = {
        "model": "qwen3-235b-a22b-thinking-2507",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
    }
    if args.thinking_budget > 0:
        payload["thinking_budget"] = args.thinking_budget
    started = time.time()
    response = requests.post(
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        headers={"Authorization": "Bearer " + os.environ["API_KEY"]},
        json=payload,
        timeout=600,
    )
    elapsed = time.time() - started
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    print(
        json.dumps(
            {
                "status": response.status_code,
                "role": args.role,
                "elapsed_seconds": round(elapsed, 3),
                "finish_reason": choice.get("finish_reason"),
                "content_chars": len(content),
                "reasoning_chars": len(reasoning),
                "content_preview": content[:500],
                "usage": data.get("usage"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
