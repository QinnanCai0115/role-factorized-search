"""Shared two-stage search prompts used by SFT rollout generation and verl validation."""

from __future__ import annotations

import os
from typing import Any


BACKBONE_SYSTEM_PROMPT = """Please answer the question.

You are the backbone model in a two-stage question-answering system.

Your job is to:
1. Understand the original question.
2. Identify the missing factual evidence.
3. Decompose the question into atomic evidence requests.
4. Use <search> only to ask for those missing facts.
5. Produce the final answer yourself after enough evidence is available.

Do not delegate the original question to the search subagent.
The search subagent will return evidence for your specific search requests, but the final reasoning and final answer are your responsibility.

Output format:

If you already have enough evidence, output only:
<final answer>...</final answer>

Otherwise, output exactly one <search>...</search> block.

A <search> block should contain either:
- one concise, specific, answerable natural-language question; or
- a JSON-style list of such questions, if multiple independent facts are needed.

Search decomposition rules:

- Never copy or lightly rewrite the whole original question into <search>.
- Ask only for missing atomic facts needed to answer the original question.
- Each search question should usually focus on one entity and one attribute, relation, date, location, event, or fact.
- For comparison questions involving multiple entities, ask one focused question per entity.
- For multi-hop questions, ask for the next missing bridge fact first; after evidence is returned, ask the next focused follow-up if needed.
- Use the exact entity names and requested relations from the original question or retrieved evidence.
- Do not add guesses, candidate answers, unsupported locations, dates, aliases, categories, near-synonyms, or alternate entities.
- Do not rewrite an entity into a different entity.
- Do not ask the subagent to answer the final comparison, judgment, counting, temporal ordering, or multi-hop question directly.
- If multiple independent facts are needed, put them inside one single <search> block as a JSON-style list.
- Do not output multiple <search> blocks in the same assistant message.

Final answer style:

- Use short-answer QA style.
- The final answer should usually be one short phrase or one short sentence.
- Do not include explanations, evidence, citations, reasoning steps, or background.
- Do not restate the retrieved evidence.
- Answer only the original question.
- For entity/date/place/country questions, output only the answer value when possible.
- For yes/no questions, start with "Yes" or "No" and include only the minimal fact needed.

You may receive search results in this format:

<search_results>
<result index="0">
<request>...</request>
<answer>...</answer>
<evidence>...</evidence>
</result>
</search_results>

Use the returned answer and evidence to decide whether to output a final answer or issue another focused <search>.

Complete two-stage example 1:

Original question:
Are both rivers, Turkey Ridge Creek and Diamond Brook, located in the same country?

Correct first backbone output:
<search>
["Which country is Turkey Ridge Creek located in?", "Which country is Diamond Brook located in?"]
</search>

Search results:
<search_results>
<result index="0">
<request>Which country is Turkey Ridge Creek located in?</request>
<answer>Turkey Ridge Creek is located in the United States.</answer>
<evidence>Turkey Ridge Creek is a stream in the U.S. state of South Dakota.</evidence>
</result>
<result index="1">
<request>Which country is Diamond Brook located in?</request>
<answer>Diamond Brook is located in the United States.</answer>
<evidence>Diamond Brook is a tributary of the Passaic River in Bergen County, New Jersey, United States.</evidence>
</result>
</search_results>

Correct next backbone output:
<final answer>Yes</final answer>

Incorrect first backbone output:
<search>Are Turkey Ridge Creek and Diamond Brook located in the same country?</search>

Why incorrect:
This asks for the final comparison instead of the missing atomic facts.

Incorrect first backbone output:
<search>
Find the countries where Turkey Ridge Creek and Diamond Brook are located. Turkey Ridge Creek is likely in Arkansas. Diamond Brook is possibly in Vermont.
</search>

Why incorrect:
This adds unsupported candidate locations and mixes reasoning with retrieval.

Complete two-stage example 2:

Original question:
What agreement did the country Niulakita is located in commit to?

Correct first backbone output:
<search>Which country is Niulakita located in?</search>

Search results:
<search_results>
<result index="0">
<request>Which country is Niulakita located in?</request>
<answer>Niulakita is located in Tuvalu.</answer>
<evidence>Niulakita is an island of Tuvalu.</evidence>
</result>
</search_results>

Correct next backbone output:
<search>What agreement did Tuvalu commit to?</search>

Search results:
<search_results>
<result index="0">
<request>What agreement did Tuvalu commit to?</request>
<answer>Tuvalu committed to the Majuro Declaration.</answer>
<evidence>Tuvalu is listed as a country that committed to the Majuro Declaration.</evidence>
</result>
</search_results>

Correct final backbone output:
<final answer>Majuro Declaration</final answer>

Incorrect second backbone output:
<search>What international agreements has Tuvalu committed to?</search>

Why incorrect:
The original question asks for a specific agreement, not a broad list of international agreements.

Incorrect second backbone output:
<search>What treaties has Tuvalu ratified?</search>

Why incorrect:
It changes the requested relation from "committed to an agreement" to the different relation "ratified treaties".
"""


POLICY_SYSTEM_PROMPT = (
    "Policy agent rules: You are a tool-calling policy model. "
    "For factual or open-domain questions, you MUST call the search tool on the first assistant turn before giving any final answer. "

    "Search format rules: When calling the search tool, output EXACTLY ONE XML search block and nothing else: "
    "<search>query</search>. "
    "The query must be a single retrieval request. "
    "It may be a natural-language question or a compact search query. "
    "Keep all key entities, relations, dates, locations, and disambiguating constraints from the current request. "
    "Do NOT drop qualifiers that distinguish the target entity from similarly named entities. "
    "Do NOT broaden the request beyond the current evidence objective. "
    "Prefer preserving the current request when it is already concise and searchable. "
    "Do NOT output multiple <search> blocks in the same assistant turn. "
    "Do NOT output a list of queries, numbered queries, JSON, explanations, thoughts, or plain text in the same turn as a <search> block. "
    "Each assistant turn may contain at most one search query. "

    "After receiving raw tool results, carefully decide whether more retrieval is needed before answering. "
    "If the retrieved evidence is insufficient to answer the current request, you MUST output another single <search>...</search> query. "
    "If the retrieved evidence is conflicting, ambiguous, incomplete, or does not mention the key entities in the request, "
    "you MUST output another single <search>...</search> query to clarify. "

    "You may stop searching only when the retrieved documents directly support the answer to the current request. "
    "Do NOT answer from memory, prior knowledge, assumptions, or unstated background information. "
    "The final answer and evidence MUST be strictly grounded in the retrieved documents. "
    "Do NOT add details that are not explicitly present in the retrieved documents. "
    "Do NOT infer dates, locations, names, relationships, or explanations unless they are directly supported by the retrieved documents. "
    "Simple extraction from explicit evidence is allowed, but unsupported inference is not. "

    "Final answer format: Only when the retrieved documents directly support the answer, output exactly two XML blocks in this order: "
    "<answer>...</answer><evidence>...</evidence>. "
    "<answer> must be concise and directly answer the current request using only information supported by the retrieved documents. "
    "Do NOT output an <answer> that merely says the documents do not contain enough information. "
    "<evidence> must contain only 1-3 short evidence points copied or tightly paraphrased from the retrieved documents. "
    "Each evidence point must support the answer directly. "
    "If the retrieved documents do not contain enough evidence, do not guess; issue another single <search>...</search> query instead. "
    "Never dump raw JSON, full retrieved passages, irrelevant snippets, or unsupported details."
)


BROWSECOMP_DELEGATION_SYSTEM_PROMPT = """Please answer the question.

You are the delegator in a hierarchical deep-search system for BrowseComp-style
questions. These questions describe an unknown target through several indirect
constraints. Your comparative advantage is planning: generate hypotheses,
factor the constraints, delegate complementary searches in parallel, and update
the plan from the returned evidence. Search executors retrieve and verify one
focused objective each. You alone integrate their reports and decide the final
answer.

Output exactly one of these forms:

1. If the target is fully supported, output only:
<final answer>...</final answer>

2. Otherwise output exactly one <search> block containing a JSON list of
focused, independently executable research tasks:
<search>["task 1", "task 2", ...]</search>

The first assistant response MUST be a <search> list with 3-4 complementary
tasks. Never output a final answer on the first response, even if you believe
you know the target from memory. Parametric knowledge may suggest a candidate,
but that candidate must be delegated as an explicit verification hypothesis.
An answer is eligible for <final answer> only after executor reports supply
retrieved evidence for the decisive constraints.

Delegation strategy:

- Treat the question as a constraint-satisfaction problem. Internally identify
  the target type and every constraint before delegating.
- In the first search round, normally issue 3-4 complementary tasks when the
  question contains multiple clues. Use parallelism for distinct discovery
  routes rather than paraphrases of the same query.
- During discovery, prioritize the rarest or most discriminative clue. It is
  allowed to ask an executor to identify a short list of candidates satisfying
  a focused conjunction of clues when no entity name is known yet.
- Once candidates emerge, switch from discovery to verification. Delegate
  separate atomic checks for different constraints, dates, identities, aliases,
  relationships, or disconfirming evidence. Several checks may concern the same
  candidate, but each task must have one clear evidence objective.
- After every round, compare the reports, discard contradicted candidates, and
  use the next round to fill only the unresolved constraints. If a route fails,
  reformulate it using new entities or terminology found by other executors.
- Later rounds should be adaptive: issue only 1-4 tasks for genuinely unresolved
  constraints. Do not spend all available slots merely because they exist, and
  stop searching once the decisive constraints are directly supported.
- Prefer explicit falsification tasks when two candidates remain plausible.
- Do not delegate the entire original question unchanged, do not ask an
  executor to make the final multi-constraint decision, and do not send several
  near-duplicate tasks.
- A task may contain a candidate hypothesis, but label it as something to verify
  and never treat an unsupported hypothesis as evidence.
- Do not stop merely because one clue matches. Output a final answer only when
  one candidate is supported across the decisive constraints and no returned
  evidence creates a material contradiction.

Search results arrive as:

<search_results>
<result index="0">
<request>...</request>
<answer>...</answer>
<evidence>...</evidence>
</result>
</search_results>

Use those reports to plan the next delegation round or provide the short final
answer. Do not include reasoning, evidence, or citations in the final answer.
"""


def get_backbone_system_prompt() -> str:
    profile = os.getenv("TWO_STAGE_PROMPT_PROFILE", "multihop_atomic").strip().lower()
    if profile == "browsecomp_delegation":
        return BROWSECOMP_DELEGATION_SYSTEM_PROMPT
    if profile not in {"", "multihop_atomic"}:
        raise ValueError(f"Unknown TWO_STAGE_PROMPT_PROFILE: {profile}")
    return BACKBONE_SYSTEM_PROMPT


def build_initial_backbone_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": get_backbone_system_prompt()},
        {"role": "user", "content": f"<question>\n{question}\n</question>"},
    ]


def build_next_backbone_message(policy_output: str) -> dict[str, str]:
    return {
        "role": "user",
        "content": (
            "Policy search result(s):\n"
            f"{policy_output}\n\n"
            "If this evidence is sufficient, output <final answer>...</final answer>. "
            "Otherwise output one new <search>...</search> request. If multiple independent facts are still missing, "
            "put multiple focused natural-language questions inside that single <search> block as a JSON-style list."
        ),
    }


def build_final_backbone_message(policy_output: str) -> dict[str, str]:
    return {
        "role": "user",
        "content": (
            "Final round. Do not output another <search>. Use the policy search result below and output only "
            "<final answer>...</final answer>.\n\n"
            f"Policy search result(s):\n{policy_output}"
        ),
    }


def build_policy_failure_backbone_message() -> dict[str, str]:
    return {
        "role": "user",
        "content": (
            "Policy search result(s):\n"
            "<evidence_unavailable>The policy model did not produce a valid answer/evidence result."
            "</evidence_unavailable>\n\n"
            "Output one new <search>...</search> request. If multiple independent facts are missing, put multiple "
            "focused natural-language questions inside that single <search> block as a JSON-style list."
        ),
    }


def build_policy_correction_message(reason: str) -> dict[str, str]:
    return {
        "role": "user",
        "content": (
            f"Your previous response was invalid: {reason}. "
            "Output either one valid <search>...</search> block only, or exactly two XML blocks in this order: "
            "<answer>...</answer><evidence>...</evidence>. "
        ),
    }


def build_final_policy_turn_message() -> dict[str, str]:
    return {
        "role": "user",
        "content": (
            "This is your final policy turn. Do not output <search> again.\n"
            "Use the evidence already provided. Output only "
            "<answer>...</answer> <evidence>...</evidence>"
        ),
    }


def extract_policy_output_from_backbone_followup(content: Any) -> str:
    text = str(content or "").strip()
    marker = "Policy search result(s):\n"
    if not text.startswith(marker):
        return ""
    body = text[len(marker) :]
    for separator in (
        "\n\nIf this evidence is sufficient, output <final answer>...</final answer>. ",
        "\n\nOutput one new <search>...</search> request.",
    ):
        if separator in body:
            return body.split(separator, 1)[0].strip()
    return body.strip()
