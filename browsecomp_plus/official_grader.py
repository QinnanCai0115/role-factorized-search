"""Dependency-light copy of the pinned official BrowseComp-Plus grader logic.

Source: texttron/BrowseComp-Plus commit 046949032b0328319cc9a02663a759ec601d9402,
``scripts_evaluation/evaluate_run.py``. Kept separate so importing the prompt
and parser does not require the official script's local-vLLM dependencies.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path


GRADER_TEMPLATE = r"""
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. 

[correct_answer]: Repeat the [correct_answer] given above.

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], in the context of this [question]. You should judge whether the extracted_final_answer is semantically equivalent to [correct_answer], allowing the extracted_final_answer to be string variations of [correct_answer]. You should also allow the extracted_final_answer to be more precise or verbose than [correct_answer], as long as its additional details are correct. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers are semantically equivalent.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\%| and 100|\%| from [response]. Put 100 if there is no confidence score available.
""".strip()


def load_ground_truth(jsonl_path: Path) -> dict[str, dict[str, str]]:
    output: dict[str, dict[str, str]] = {}
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            row = json.loads(raw)
            output[str(row["query_id"])] = {"question": row["query"], "answer": row["answer"]}
    return output


def load_qrel_data(qrel_path: Path) -> dict[str, list[str]]:
    output: dict[str, list[str]] = defaultdict(list)
    with qrel_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            fields = raw.split()
            if not fields:
                continue
            if len(fields) != 4:
                raise ValueError(f"Expected 4 parts in line: {raw.rstrip()}")
            output[fields[0]].append(fields[2])
    return dict(output)


def create_judge_prompt(question: str, response: str, correct_answer: str) -> str:
    return GRADER_TEMPLATE.format(question=question, response=response, correct_answer=correct_answer)


def parse_judge_response(judge_response: str) -> dict:
    result = {
        "extracted_final_answer": None,
        "reasoning": None,
        "correct": None,
        "confidence": None,
        "parse_error": False,
    }
    if not judge_response:
        result["parse_error"] = True
        return result
    answer_match = re.search(
        r"\*\*extracted_final_answer:\*\*\s*(.*?)(?=\n|$)", judge_response, re.IGNORECASE | re.DOTALL
    )
    if not answer_match:
        answer_match = re.search(
            r"\*\*extracted_final_answer\*\*:\s*(.*?)(?=\n|$)", judge_response, re.IGNORECASE | re.DOTALL
        )
    if not answer_match:
        answer_match = re.search(
            r"extracted_final_answer:\s*(.*?)(?=\n|$)", judge_response, re.IGNORECASE | re.DOTALL
        )
    if answer_match:
        result["extracted_final_answer"] = answer_match.group(1).strip()
    reasoning_match = re.search(
        r"\*\*reasoning:\*\*\s*(.*?)(?=\n\*\*correct:\*\*|\n\*\*correct\*\*:|\ncorrect:|$)",
        judge_response,
        re.IGNORECASE | re.DOTALL,
    )
    if not reasoning_match:
        reasoning_match = re.search(
            r"\*\*reasoning\*\*:\s*(.*?)(?=\n\*\*correct:\*\*|\n\*\*correct\*\*:|\ncorrect:|$)",
            judge_response,
            re.IGNORECASE | re.DOTALL,
        )
    if not reasoning_match:
        reasoning_match = re.search(r"reasoning:\s*(.*?)(?=\ncorrect:|$)", judge_response, re.IGNORECASE | re.DOTALL)
    if reasoning_match:
        result["reasoning"] = reasoning_match.group(1).strip()
    correct_match = re.search(r"\*\*correct:\*\*\s*(yes|no)", judge_response, re.IGNORECASE)
    if not correct_match:
        correct_match = re.search(r"\*\*correct\*\*:\s*(yes|no)", judge_response, re.IGNORECASE)
    if not correct_match:
        correct_match = re.search(r"correct:\s*(yes|no)", judge_response, re.IGNORECASE)
    if correct_match:
        result["correct"] = correct_match.group(1).lower() == "yes"
    confidence_match = re.search(r"\*\*confidence:\*\*\s*(\d+(?:\.\d+)?)\s*%?", judge_response, re.IGNORECASE)
    if not confidence_match:
        confidence_match = re.search(r"\*\*confidence\*\*:\s*(\d+(?:\.\d+)?)\s*%?", judge_response, re.IGNORECASE)
    if not confidence_match:
        confidence_match = re.search(r"confidence:\s*(\d+(?:\.\d+)?)\s*%?", judge_response, re.IGNORECASE)
    if confidence_match:
        result["confidence"] = min(100.0, float(confidence_match.group(1)))
    if result["correct"] is None:
        result["parse_error"] = True
    return result


def extract_citations_from_response(response_text: str) -> list[str]:
    """Match the pinned official evaluator's ASCII/full-width citation parser."""
    if not response_text:
        return []
    single_matches = re.findall(r"\[(\d+)\]", response_text)
    multi_matches = re.findall(r"\[([^\[\]]*?)\]", response_text)
    single_fullwidth_matches = re.findall(r"【(\d+)】", response_text)
    multi_fullwidth_matches = re.findall(r"【([^【】]*?)】", response_text)
    docids = set(single_matches) | set(single_fullwidth_matches)
    for match in multi_matches:
        if match not in single_matches:
            docids.update(re.findall(r"\d+", match))
    for match in multi_fullwidth_matches:
        if match not in single_fullwidth_matches:
            docids.update(re.findall(r"\d+", match))
    return list(docids)


def citation_metrics(cited_docids: list[str], relevant_docids: list[str]) -> dict[str, float | int]:
    cited = set(cited_docids)
    relevant = set(relevant_docids)
    overlap = cited & relevant
    return {
        "num_citations": len(cited_docids),
        "num_relevant": len(relevant_docids),
        "precision": len(overlap) / len(cited_docids) if cited_docids else 0.0,
        "recall": len(overlap) / len(relevant_docids) if relevant_docids else 0.0,
    }

