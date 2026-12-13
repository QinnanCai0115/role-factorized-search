from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


class BrowseCompPlusPipelineTest(unittest.TestCase):
    def run_script(self, relative_path: str, *args: str) -> None:
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / relative_path), *args],
            cwd=PROJECT_ROOT,
            check=True,
            text=True,
            capture_output=True,
        )

    def test_official_parser(self) -> None:
        from browsecomp_plus.official_grader import (
            GRADER_TEMPLATE,
            citation_metrics,
            extract_citations_from_response,
            parse_judge_response,
        )

        self.assertIn(r"0|\%|", GRADER_TEMPLATE)
        parsed = parse_judge_response(
            "extracted_final_answer: Paris\nreasoning: exact match\ncorrect: yes\nconfidence: 100%"
        )
        self.assertEqual(parsed["extracted_final_answer"], "Paris")
        self.assertTrue(parsed["correct"])
        self.assertFalse(parsed["parse_error"])
        self.assertEqual(parsed["confidence"], 100.0)
        citations = extract_citations_from_response("Evidence [12, 34] and 【56】")
        self.assertEqual(set(citations), {"12", "34", "56"})
        self.assertEqual(citation_metrics(citations, ["34", "99"])["recall"], 0.5)

    def test_export_summarize_and_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest = root / "manifest.json"
            write_json(manifest, {"query_ids": ["q1", "q2"], "subset_size": 2})
            traces = root / "traces.jsonl"
            finals = root / "finals.jsonl"
            trace_rows = []
            final_rows = []
            for index, qid in enumerate(("q1", "q2")):
                trace_rows.append(
                    {
                        "uid": qid,
                        "source_index": index,
                        "policy_round_count": 1,
                        "elapsed_seconds": 1.0 + index,
                        "model_pair": {"backbone_model": "D", "policy_model": "E"},
                        "api_call_stats": [
                            {"stage": "backbone", "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
                            {"stage": "policy", "usage": {"prompt_tokens": 20, "completion_tokens": 4}},
                        ],
                        "policy_rounds": [
                            {
                                "assistant_message_trace": [{"content": "done"}],
                                "tool_trace": [
                                    {
                                        "response": {
                                            "status": "success",
                                            "docs": [{"doc_id": f"d{index + 1}"}],
                                        }
                                    }
                                ],
                            }
                        ],
                    }
                )
                final_rows.append(
                    {
                        "uid": qid,
                        "qwen32b_final_answer": f"answer-{qid}",
                        "elapsed_seconds": 0.5,
                        "token_usage": {"prompt_tokens": 5, "completion_tokens": 1},
                    }
                )
            write_jsonl(traces, trace_rows)
            write_jsonl(finals, final_rows)
            snapshot = root / "snapshot.json"
            write_json(snapshot, {"config_label": "A"})
            exported_a = root / "predictions" / "A"
            self.run_script(
                "browsecomp_plus/export_official_runs.py",
                "--traces",
                str(traces),
                "--final-answers",
                str(finals),
                "--manifest",
                str(manifest),
                "--output-dir",
                str(exported_a),
                "--config-label",
                "A",
                "--config-snapshot",
                str(snapshot),
            )
            exported = json.loads((exported_a / "q1.json").read_text(encoding="utf-8"))
            self.assertEqual(exported["retrieved_docids"], ["d1"])
            self.assertEqual(exported["efficiency"]["total_sub_agent_tokens"], 24)

            scores = {
                "A": {"q1": False, "q2": False},
                "B": {"q1": True, "q2": False},
                "C": {"q1": False, "q2": True},
                "D": {"q1": True, "q2": True},
            }
            eval_root = root / "official"
            for config, config_scores in scores.items():
                prediction_dir = root / "predictions" / config
                prediction_dir.mkdir(parents=True, exist_ok=True)
                for qid in ("q1", "q2"):
                    prediction = dict(json.loads((exported_a / f"{qid}.json").read_text(encoding="utf-8")))
                    prediction["metadata"] = {"config_label": config}
                    write_json(prediction_dir / f"{qid}.json", prediction)
                    write_json(
                        eval_root / config / f"{qid}_eval.json",
                        {
                            "query_id": qid,
                            "json_path": str((prediction_dir / f"{qid}.json").resolve()),
                            "response": f"answer-{qid}",
                            "correct_answer": f"answer-{qid}",
                            "judge_result": {"correct": config_scores[qid], "parse_error": False},
                            "retrieval": {"recall": 1.0 if qid == "q1" else 0.0},
                        },
                    )

            metrics = root / "metrics.json"
            table = root / "table.md"
            self.run_script(
                "browsecomp_plus/summarize_results.py",
                "--prediction-root",
                str(root / "predictions"),
                "--official-eval-root",
                str(eval_root),
                "--manifest",
                str(manifest),
                "--configs",
                "A",
                "B",
                "C",
                "D",
                "--output",
                str(metrics),
                "--table",
                str(table),
            )
            metric_data = json.loads(metrics.read_text(encoding="utf-8"))
            self.assertEqual(metric_data["configs"]["A"]["official_score_percent"], 0.0)
            self.assertEqual(metric_data["configs"]["D"]["official_score_percent"], 100.0)

            bootstrap = root / "bootstrap.json"
            rebuttal = root / "rebuttal.md"
            self.run_script(
                "browsecomp_plus/paired_bootstrap.py",
                "--metrics",
                str(metrics),
                "--matrix",
                str(PROJECT_ROOT / "browsecomp_plus/configs/experiment_matrix.json"),
                "--resamples",
                "200",
                "--seed",
                "42",
                "--output",
                str(bootstrap),
                "--rebuttal-summary",
                str(rebuttal),
            )
            bootstrap_data = json.loads(bootstrap.read_text(encoding="utf-8"))
            self.assertEqual(bootstrap_data["delegation_gain_points"], 50.0)
            self.assertEqual(bootstrap_data["execution_gain_points"], 50.0)
            self.assertEqual(bootstrap_data["delegation_to_execution_ratio"], 1.0)
            self.assertIn("similar observed gains", rebuttal.read_text(encoding="utf-8"))

            trace_root = root / "behavior_traces"
            write_jsonl(trace_root / "B" / "orchestrator_traces.jsonl", trace_rows)
            write_jsonl(trace_root / "D" / "orchestrator_traces.jsonl", trace_rows)
            qrels = root / "qrel_evidence.txt"
            qrels.write_text("q1 0 d1 1\nq2 0 d2 1\n", encoding="utf-8")
            behavior = root / "behavior.json"
            behavior_table = root / "behavior.md"
            self.run_script(
                "browsecomp_plus/analyze_behavior.py",
                "--trace-root",
                str(trace_root),
                "--official-eval-root",
                str(eval_root),
                "--manifest",
                str(manifest),
                "--qrel-evidence",
                str(qrels),
                "--configs",
                "B",
                "D",
                "--baseline-config",
                "B",
                "--comparison-config",
                "D",
                "--output",
                str(behavior),
                "--table",
                str(behavior_table),
            )
            behavior_data = json.loads(behavior.read_text(encoding="utf-8"))
            self.assertEqual(behavior_data["configs"]["B"]["retry_rate"], 0.0)
            self.assertEqual(
                behavior_data["executor_comparison"]["by_baseline_depth"]["1 search"]["delta_points"],
                50.0,
            )


if __name__ == "__main__":
    unittest.main()
