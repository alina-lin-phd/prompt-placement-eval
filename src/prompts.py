"""Centralized prompt text and shared prompt builders.

Every prompt string that is part of the experimental manipulation lives here, so the
full prompt surface maps to a single methods appendix and cannot drift between modules.
Task descriptions and category definitions stay in the YAML taxonomies; the per-condition
logic that decides *which* builder each condition uses stays in the test modules.
"""
import json

def prose_system_prompt(task_description: str, categories: dict[str, str]) -> str:
    """Task description followed by category definitions as a plain prose list."""
    lines = [task_description, "", "Categories:"]
    lines += [f"- {cat}: {desc}" for cat, desc in categories.items()]
    return "\n".join(lines)


def defs_block(categories: dict[str, str]) -> str:
    """Just the category definitions block (no task description)."""
    return "Categories:\n" + "\n".join(f"- {c}: {d}" for c, d in categories.items())


def json_block_system_prompt(task_description: str, categories: dict[str, str]) -> str:
    """Task description followed by category definitions inside a JSON code block."""
    return "\n".join([
        task_description,
        "",
        "Categories are defined as follows:",
        "```json",
        json.dumps(categories, indent=2),
        "```",
    ])


def freeform_instruction(categories: list[str]) -> str:
    """Appended to the system prompt in free-form (no-schema) output mode."""
    options = ", ".join(categories)
    return f"\n\nRespond with exactly one of the following labels and nothing else: {options}."


def freeform_multi_instruction(fields: dict[str, dict]) -> str:
    """Appended to the system prompt in free-form (no-schema) MULTI-field mode.

    With no schema enforcing structure, the model still needs to know which fields to emit and
    each field's allowed labels, and a fixed output format so the labels can be parsed back.
    Definitions (what each label means) live wherever the condition places them (system/user);
    this only fixes the field list, the allowed labels, and the line format.
    """
    lines = [
        "",
        "",
        "Output exactly one line per field, in this format:",
        "field_name: label",
        "",
        "Use all and only these fields, choosing one allowed label for each:",
    ]
    for name, fdef in fields.items():
        lines.append(f"- {name}: {' / '.join(fdef['enum'])}")
    lines += ["", "Output only these lines and nothing else."]
    return "\n".join(lines)


# Multi-field in-schema chain-of-thought field descriptions (H5 grounding conditions).
# Global: one reasoning field generated before any labels. Per-field: a reasoning field
# generated immediately before each label, so each decision is conditioned on freshly
# regenerated, locally-grounded context.
MULTI_COT_GLOBAL_DESCRIPTION = (
    "Think through all the field definitions and how they apply to the input before giving any labels."
)
MULTI_COT_FIELD_DESCRIPTION = (
    "Think through this field's definition and how it applies to the input before choosing its label."
)


# --- scaffolding strings (one per condition that needs fixed instruction text) ---

# H1 T1b: neutral filler used to create distance between definitions and output.
FILLER_PREAMBLE = (
    "You are a meticulous data labeler. Work carefully and consider the whole message "
    "before deciding. Do not invent categories and do not explain your choice; apply the "
    "definitions exactly as written."
)

# H4 T4a: explicit reasoning instruction added to the system prompt.
REASONING_INSTRUCTION = (
    "Before classifying, carefully reason through each category definition "
    "and how it applies to the input. Do not rely on surface-level patterns."
)

# H5 (independent arm) hybrid: high-level framing in the prompt, full definitions left to the schema.
HYBRID_INSTRUCTION = (
    "Classify the text across the defined dimensions. "
    "Consult each field's definition carefully — the categories are novel and specific."
)

# Tool / schema descriptions used by the structured-output calls.
SINGLE_TOOL_DESCRIPTION = "Classify the input into exactly one of the defined categories."
MULTI_TOOL_DESCRIPTION = "Classify the input across all defined fields."

# H2 T2a: description of the in-schema chain-of-thought field placed before the answer.
COT_FIELD_DESCRIPTION = "Think through each category definition before deciding."
