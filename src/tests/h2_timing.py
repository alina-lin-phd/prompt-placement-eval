"""
H2 — Temporal Commitment
The model's semantic interpretation is finalized before it fills in structured output
fields. Schema descriptions arrive too late to influence the decision.

Conditions:
  schema_only      definitions in schema, no system prompt guidance (failing baseline)
  schema_with_cot  definitions in schema + a reasoning field before the category field,
                   forcing the model to reason within the output stage before committing

Primary H2 signal: compare reasoning=none vs. reasoning=medium across models —
built-in reasoning effectively inserts CoT before the output stage.
The schema_with_cot condition tests whether explicit CoT achieves the same recovery.
"""
import csv

from classify import classify
from runner import DEFAULT_WORKERS, parallel_map
from score import score_condition

CONDITIONS = ["schema_only", "schema_with_cot"]


def _condition_config(condition: str, taxonomy: dict) -> tuple[str, dict | None, bool]:
    """Returns (system_prompt, schema_descriptions, cot_field)."""
    task_desc = taxonomy["task_description"]
    categories = taxonomy["categories"]

    if condition == "schema_only":
        return task_desc, categories, False

    if condition == "schema_with_cot":
        return task_desc, categories, True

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
        system_prompt, schema_descriptions, cot_field = _condition_config(condition, taxonomy)

        def classify_one(q, system_prompt=system_prompt, schema_descriptions=schema_descriptions, cot_field=cot_field):
            return classify(
                query=q,
                system_prompt=system_prompt,
                categories=categories,
                schema_descriptions=schema_descriptions,
                cot_field=cot_field,
                model_config=model_config,
                api_keys=api_keys,
            )["category"]

        desc = condition
        predictions = parallel_map(classify_one, queries, workers, desc)
        results[condition] = score_condition(predictions, ground_truth, categories)

    return results
