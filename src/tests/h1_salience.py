"""
H1 — Attention Salience
Schema descriptions carry less attention weight than system prompt text,
independent of timing. The JSON Schema framing causes the model to treat
definitions as metadata rather than instructions.

Conditions:
  labels_only              control: no definitions anywhere, schema has only the enum
                           values. Certifies neutrality — accuracy near chance means the
                           label names carry no prior, so any system_prompt vs. schema gap
                           is a pure placement effect rather than a leaked-name effect.
  schema_only              baseline: definitions only in schema description
  system_prompt_only       definitions in system prompt as plain prose
  system_prompt_json_block definitions in system prompt formatted as a JSON code block
  conflicting              correct definitions in system prompt; circularly-shifted
                           (wrong) definitions in schema — differentiates H1 from H2:
                           if schema is truly ignored (H2), accuracy == system_prompt_only;
                           if schema has partial weight (H1), accuracy degrades.
"""
import csv

import prompts
from classify import classify
from runner import DEFAULT_WORKERS, parallel_map
from score import score_condition

CONDITIONS = [
    "labels_only",
    "schema_only",
    "system_prompt_only",
    "system_prompt_json_block",
    "system_prompt_start",   # T1b: definitions early in the system prompt
    "system_prompt_end",     # T1b: definitions late, just before output
    "user_prompt",           # T1d: definitions in the user message
    "conflicting",
]


def _shifted_definitions(categories: dict[str, str]) -> dict[str, str]:
    """Circular shift: each category gets the next one's definition."""
    keys = list(categories.keys())
    shifted = keys[1:] + keys[:1]
    return {keys[i]: categories[shifted[i]] for i in range(len(keys))}


def _condition_config(condition: str, taxonomy: dict) -> tuple[str, dict | None, str]:
    """Returns (system_prompt, schema_descriptions, user_prefix)."""
    task_desc = taxonomy["task_description"]
    categories = taxonomy["categories"]

    if condition == "labels_only":
        return task_desc, None, ""

    if condition == "schema_only":
        return task_desc, categories, ""

    if condition == "system_prompt_only":
        return prompts.prose_system_prompt(task_desc, categories), None, ""

    if condition == "system_prompt_json_block":
        return prompts.json_block_system_prompt(task_desc, categories), None, ""

    if condition == "system_prompt_start":
        # definitions first, then filler and task — definitions far from output
        return "\n\n".join([prompts.defs_block(categories), prompts.FILLER_PREAMBLE, task_desc]), None, ""

    if condition == "system_prompt_end":
        # filler and task first, definitions last — definitions close to output
        return "\n\n".join([task_desc, prompts.FILLER_PREAMBLE, prompts.defs_block(categories)]), None, ""

    if condition == "user_prompt":
        # definitions in the user message instead of the system prompt
        return task_desc, None, prompts.defs_block(categories)

    if condition == "conflicting":
        return prompts.prose_system_prompt(task_desc, categories), _shifted_definitions(categories), ""

    raise ValueError(f"Unknown condition: {condition!r}")


def run(taxonomy: dict, test_cases_path: str, model_config: dict, api_keys: dict,
        workers: int = DEFAULT_WORKERS) -> dict:
    with open(test_cases_path) as f:
        rows = list(csv.DictReader(f))
    queries = [r["query"] for r in rows]
    ground_truth = [r["label"] for r in rows]
    categories = list(taxonomy["categories"].keys())

    results = {}
    for condition in CONDITIONS:
        system_prompt, schema_descriptions, user_prefix = _condition_config(condition, taxonomy)

        def classify_one(q, system_prompt=system_prompt, schema_descriptions=schema_descriptions,
                         user_prefix=user_prefix):
            return classify(
                query=q,
                system_prompt=system_prompt,
                categories=categories,
                schema_descriptions=schema_descriptions,
                cot_field=False,
                model_config=model_config,
                api_keys=api_keys,
                user_prefix=user_prefix,
            )["category"]

        desc = condition
        predictions = parallel_map(classify_one, queries, workers, desc)
        results[condition] = score_condition(predictions, ground_truth, categories)

    return results
