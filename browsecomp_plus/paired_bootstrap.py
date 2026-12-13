#!/usr/bin/env python3
"""Paired bootstrap and rebuttal summary for BrowseComp-Plus capacity arms."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Any


COMPARISONS = [
    ("B", "A", "Delegation gain (B - A)"),
    ("C", "A", "Execution gain (C - A)"),
    ("D", "B", "Execution gain under strong delegation (D - B)"),
    ("B", "C", "Allocation gap (B - C)"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rebuttal-summary", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-ef", action="store_true")
    return parser.parse_args()


def quantile(sorted_values: list[float], fraction: float) -> float:
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def paired_ci(deltas: list[float], resamples: int, rng: random.Random) -> tuple[float, float, float]:
    n = len(deltas)
    draws = [statistics.fmean(deltas[rng.randrange(n)] for _ in range(n)) for _ in range(resamples)]
    draws.sort()
    return statistics.fmean(deltas), quantile(draws, 0.025), quantile(draws, 0.975)


def comparison(metrics: dict[str, Any], left: str, right: str, resamples: int, rng: random.Random) -> dict[str, Any]:
    left_rows = metrics["configs"][left]["per_query"]
    right_rows = metrics["configs"][right]["per_query"]
    if set(left_rows) != set(right_rows):
        raise ValueError(f"Paired sample mismatch: {left} vs {right}")
    ids = sorted(left_rows)
    deltas = [
        100.0 * (float(left_rows[qid]["official_correct"]) - float(right_rows[qid]["official_correct"]))
        for qid in ids
    ]
    point, lower, upper = paired_ci(deltas, resamples, rng)
    return {
        "left": left,
        "right": right,
        "n": len(ids),
        "delta_points": point,
        "ci95_lower": lower,
        "ci95_upper": upper,
    }


def fmt(value: float) -> str:
    return f"{value:+.2f}"


def main() -> int:
    args = parse_args()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    requested = list(COMPARISONS)
    if args.include_ef:
        requested.append(("E", "F", "SFT-vs-frontier executor (E - F)"))
    for left, right, _ in requested:
        if left not in metrics["configs"] or right not in metrics["configs"]:
            raise ValueError(f"Missing configuration required for {left} - {right}")

    rng = random.Random(args.seed)
    rows: list[dict[str, Any]] = []
    for left, right, label in requested:
        row = comparison(metrics, left, right, args.resamples, rng)
        row["label"] = label
        rows.append(row)
    by_pair = {(row["left"], row["right"]): row for row in rows}
    delta_d = by_pair[("B", "A")]["delta_points"]
    delta_e = by_pair[("C", "A")]["delta_points"]
    ratio = None if abs(delta_e) < 0.5 else delta_d / delta_e
    result = {
        "benchmark": metrics["benchmark"],
        "subset_size": metrics["subset_size"],
        "resamples": args.resamples,
        "seed": args.seed,
        "comparisons": rows,
        "delegation_gain_points": delta_d,
        "execution_gain_points": delta_e,
        "delegation_to_execution_ratio": ratio,
        "ratio_omission_rule": "omit when |execution gain| < 0.5 percentage points",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    gap = delta_d - delta_e
    if delta_d > 0.0 and gap > 1.0:
        interpretation = (
            "Delegation capacity has the larger observed gain on BrowseComp-Plus under the within-family Qwen3 comparison."
        )
    elif delta_d > 0.0 and gap > 0.0:
        interpretation = (
            "Delegation capacity has a numerically larger gain, although the margin over execution capacity is modest."
        )
    elif abs(gap) <= 1.0:
        interpretation = (
            "Delegation and execution capacity have similar observed gains on BrowseComp-Plus."
        )
    else:
        interpretation = (
            "Execution capacity yields the larger gain on BrowseComp-Plus; this may reflect harder retrieval, ambiguous "
            "delegated queries, longer execution horizons, or source-selection difficulty."
        )

    budget = matrix["budget"]
    retrieval = matrix["retrieval"]
    lines = [
        f"# BrowseComp-Plus-{metrics['subset_size']} rebuttal summary",
        "",
        "## Experimental setup",
        "",
        f"- Benchmark: BrowseComp-Plus, fixed {metrics['subset_size']}-query seed-42 subset.",
        f"- Retriever: official fixed corpus and BM25 index; top-k={retrieval['search_top_k']} per call.",
        f"- Search budget: Main rounds={budget['main_max_rounds']}, Sub turns={budget['sub_max_turns']}, "
        f"maximum delegated queries per round={budget['max_delegated_queries_per_round']}.",
        "- Models: within-family Qwen3-1.7B/Qwen3-32B 2x2 capacity allocation.",
        "- Answer generator: fixed Qwen3-32B for all configurations.",
        "- Primary metric: official BrowseComp-Plus Qwen3-32B judge accuracy.",
        f"- Statistics: paired question-level bootstrap, {args.resamples:,} resamples, seed={args.seed}.",
        "",
        "## Main result",
        "",
    ]
    for row in rows:
        lines.append(
            f"- {row['label']}: {fmt(row['delta_points'])} points "
            f"(95% CI [{fmt(row['ci95_lower'])}, {fmt(row['ci95_upper'])}])."
        )
    if ratio is None:
        lines.append("- ΔD/ΔE is not reported because |ΔE| is below 0.5 point and the ratio would be unstable.")
    else:
        lines.append(f"- ΔD/ΔE = {ratio:.2f}.")
    lines.extend(["", "## Interpretation", "", interpretation, ""])
    args.rebuttal_summary.parent.mkdir(parents=True, exist_ok=True)
    args.rebuttal_summary.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"bootstrap": str(args.output), "rebuttal_summary": str(args.rebuttal_summary)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
