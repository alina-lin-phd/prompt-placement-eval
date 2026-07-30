import json
import re
from typing import Optional

import prompts


def classify_multi(
    query: str,
    system_prompt: str,
    fields: dict[str, dict],
    schema_descriptions: Optional[dict[str, str]],
    model_config: dict,
    api_keys: dict,
    user_prefix: str = "",
    structured: bool = True,
    cot: Optional[str] = None,
) -> dict[str, str]:
    """
    Classify a query across multiple fields simultaneously.

    fields: {field_name: {"enum": [...], "description": str}}
    schema_descriptions: if provided, maps field_name -> description to embed in schema.
                         Fields absent from this dict get no schema description.
                         Pass None to embed no descriptions in schema.
    user_prefix: text prepended to the query in the user message (definitions placed in the
                 user prompt rather than the system prompt). Empty by default.
    structured: when True (default), constrain output via JSON schema / tool. When False,
                request free-form 'field: label' lines and parse them (no schema present).
    cot: None | "global" | "per_field" -- in-schema reasoning placement (structured mode only).

    Returns {field_name: predicted_label} for all fields (reasoning keys stripped).
    """
    provider = model_config["provider"]
    if provider == "openai":
        return _call_openai_multi(query, system_prompt, fields, schema_descriptions, model_config,
                                  api_keys["openai"], user_prefix, structured, cot)
    if provider == "anthropic":
        return _call_anthropic_multi(query, system_prompt, fields, schema_descriptions, model_config,
                                     api_keys["anthropic"], user_prefix, structured, cot)
    raise ValueError(f"Unknown provider: {provider!r}")


def classify(
    query: str,
    system_prompt: str,
    categories: list[str],
    schema_descriptions: Optional[dict[str, str]],
    cot_field: bool,
    model_config: dict,
    api_keys: dict,
    user_prefix: str = "",
    structured: bool = True,
) -> dict:
    """
    Classify a query into one of the given categories.

    Returns {"category": str}, or {"reasoning": str, "category": str} when cot_field=True.

    schema_descriptions: if provided, category definitions are embedded in the output schema.
                         if None, schema contains only the enum values.
    user_prefix: text prepended to the query in the user message (e.g. definitions placed
                 in the user prompt rather than the system prompt). Empty by default.
    structured: when True (default), constrain output via JSON schema / tool. When False,
                request free-form text and parse the label out (no schema present at all).
    """
    provider = model_config["provider"]
    if provider == "openai":
        return _call_openai(query, system_prompt, categories, schema_descriptions, cot_field,
                            model_config, api_keys["openai"], user_prefix, structured)
    if provider == "anthropic":
        return _call_anthropic(query, system_prompt, categories, schema_descriptions, cot_field,
                               model_config, api_keys["anthropic"], user_prefix, structured)
    raise ValueError(f"Unknown provider: {provider!r}")


def _user_content(query: str, user_prefix: str) -> str:
    return f"{user_prefix}\n\n{query}" if user_prefix else query


def _parse_freeform(text: str, categories: list[str]) -> dict:
    """Extract a category label from free-form model text."""
    cleaned = text.strip().strip(".\"'` ").lower()
    for cat in categories:
        if cleaned == cat.lower():
            return {"category": cat}
    # fall back to first label that appears as a token in the response
    for cat in categories:
        if cat.lower() in cleaned:
            return {"category": cat}
    return {"category": text.strip()}  # unmatched: recorded as-is, scored wrong


# Anthropic models that take adaptive thinking + output_config.effort instead of
# budget_tokens. budget_tokens is rejected (400) on Opus 4.7/4.8 and deprecated on
# Opus 4.6 / Sonnet 4.6, so these route to the effort API.
# OpenAI models that reject an explicit temperature value (only the default of 1 is accepted).
# For these models, omit temperature entirely regardless of reasoning mode.
_NO_TEMP_MODELS = {
    "gpt-5.5",
}

_EFFORT_MODELS = {
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-fable-5",
}


def _apply_anthropic_thinking(kwargs: dict, model_config: dict) -> None:
    """Set thinking / effort / temperature on Anthropic request kwargs by model and level.

    - Effort-capable models (see _EFFORT_MODELS): adaptive thinking + output_config.effort.
    - Older models: extended thinking via budget_tokens.
    - thinking absent or 'none': temperature 0 (deterministic).
    Mutates kwargs in place.
    """
    thinking = model_config.get("thinking", "none")
    if not thinking or thinking == "none":
        # Effort-capable models deprecate the temperature parameter entirely.
        if model_config["id"] not in _EFFORT_MODELS:
            kwargs["temperature"] = 0
        return

    if model_config["id"] in _EFFORT_MODELS:
        # adaptive thinking requires the default temperature, so leave temperature unset
        kwargs["thinking"] = {"type": "adaptive"}
        kwargs["output_config"] = {"effort": thinking}  # low | medium | high
        kwargs["max_tokens"] = max(kwargs.get("max_tokens", 0), 8192)
    else:
        budget = {"low": 2000, "medium": 8000, "high": 16000}.get(thinking, 8000)
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget}
        kwargs["max_tokens"] = budget + 1024


# --- multi-field schema builder ---

def _multi_field_schema(fields: dict[str, dict], schema_descriptions: Optional[dict[str, str]],
                        cot: Optional[str] = None) -> dict:
    """Build the multi-field output schema.

    cot=None      : one enum property per field.
    cot="global"  : a single reasoning property generated before all field labels.
    cot="per_field": a reasoning property generated immediately before each field's label.

    Property insertion order is the generation order under strict structured output, so the
    reasoning slots are emitted before the labels they precede. Reasoning keys are suffixed
    __reasoning and stripped from the result before scoring (see _field_labels_only).
    """
    properties: dict = {}
    if cot == "global":
        properties["__reasoning"] = {"type": "string", "description": prompts.MULTI_COT_GLOBAL_DESCRIPTION}
    for field_name, field_def in fields.items():
        if cot == "per_field":
            properties[f"{field_name}__reasoning"] = {
                "type": "string", "description": prompts.MULTI_COT_FIELD_DESCRIPTION}
        prop: dict = {"type": "string", "enum": field_def["enum"]}
        if schema_descriptions and field_name in schema_descriptions:
            prop["description"] = schema_descriptions[field_name]
        properties[field_name] = prop
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties.keys()),
        "additionalProperties": False,
    }


def _field_labels_only(raw: dict, fields: dict[str, dict]) -> dict:
    """Keep only the real field labels, dropping any reasoning keys. Missing fields -> ""
    (recorded as a miss when scored)."""
    return {name: raw.get(name, "") for name in fields}


def _parse_freeform_multi(text: str, fields: dict[str, dict]) -> dict:
    """Extract {field: label} pairs from free-form 'field: label' lines. Unmatched or
    out-of-enum values are kept as-is (scored wrong); missing fields become "" (scored wrong),
    so the cost of having no schema to enforce structure shows up directly in accuracy."""
    out: dict = {}
    for name, fdef in fields.items():
        m = re.search(rf"^\s*{re.escape(name)}\s*[:=]\s*(\S+)", text, re.MULTILINE)
        val = m.group(1).strip().strip(".,;\"'`") if m else ""
        out[name] = val
    return out


def _call_openai_multi(query, system_prompt, fields, schema_descriptions, model_config, api_key,
                       user_prefix="", structured=True, cot=None) -> dict:
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    system = system_prompt if structured else system_prompt + prompts.freeform_multi_instruction(fields)
    kwargs: dict = {
        "model": model_config["id"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": _user_content(query, user_prefix)},
        ],
    }
    if structured:
        schema = _multi_field_schema(fields, schema_descriptions, cot)
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "classification", "strict": True, "schema": schema},
        }
    reasoning = model_config.get("reasoning", "none")
    if reasoning and reasoning != "none":
        kwargs["reasoning_effort"] = reasoning
    elif model_config["id"] not in _NO_TEMP_MODELS:
        kwargs["temperature"] = 0

    response = client.chat.completions.create(**kwargs)
    content = response.choices[0].message.content
    if structured:
        return _field_labels_only(json.loads(content), fields)
    return _parse_freeform_multi(content, fields)


def _call_anthropic_multi(query, system_prompt, fields, schema_descriptions, model_config, api_key,
                          user_prefix="", structured=True, cot=None) -> dict:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)

    system = system_prompt if structured else system_prompt + prompts.freeform_multi_instruction(fields)
    # per-field reasoning emits a string before each of N labels, so allow more output room.
    kwargs: dict = {
        "model": model_config["id"],
        "max_tokens": 4096 if cot == "per_field" else 2048,
        "system": system,
        "messages": [{"role": "user", "content": _user_content(query, user_prefix)}],
    }
    if structured:
        input_schema = _multi_field_schema(fields, schema_descriptions, cot)
        input_schema.pop("additionalProperties", None)
        kwargs["tools"] = [{
            "name": "classify",
            "description": prompts.MULTI_TOOL_DESCRIPTION,
            "input_schema": input_schema,
        }]
        kwargs["tool_choice"] = {"type": "tool", "name": "classify"}
    _apply_anthropic_thinking(kwargs, model_config)

    response = client.messages.create(**kwargs)
    if structured:
        tool_block = next(b for b in response.content if b.type == "tool_use")
        return _field_labels_only(tool_block.input, fields)
    text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
    return _parse_freeform_multi(text, fields)


# --- single-field schema builders ---

def _category_description(categories: list[str], descriptions: dict[str, str]) -> str:
    lines = [f"- {cat}: {descriptions[cat]}" for cat in categories if cat in descriptions]
    return "\n".join(lines)


def _output_schema(categories: list[str], schema_descriptions: Optional[dict], cot_field: bool) -> dict:
    properties: dict = {}
    required: list[str] = []

    if cot_field:
        properties["reasoning"] = {
            "type": "string",
            "description": prompts.COT_FIELD_DESCRIPTION,
        }
        required.append("reasoning")

    category_prop: dict = {"type": "string", "enum": categories}
    if schema_descriptions:
        category_prop["description"] = _category_description(categories, schema_descriptions)

    properties["category"] = category_prop
    required.append("category")

    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


# --- OpenAI ---

def _call_openai(query, system_prompt, categories, schema_descriptions, cot_field, model_config,
                 api_key, user_prefix="", structured=True) -> dict:
    from openai import OpenAI
    client = OpenAI(api_key=api_key)

    reasoning = model_config.get("reasoning", "none")
    reasoning_on = bool(reasoning and reasoning != "none")

    system = system_prompt if structured else system_prompt + prompts.freeform_instruction(categories)
    kwargs: dict = {
        "model": model_config["id"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": _user_content(query, user_prefix)},
        ],
    }
    if structured:
        schema = _output_schema(categories, schema_descriptions, cot_field)
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "classification", "strict": True, "schema": schema},
        }
    if reasoning_on:
        kwargs["reasoning_effort"] = reasoning
    elif model_config["id"] not in _NO_TEMP_MODELS:
        kwargs["temperature"] = 0

    response = client.chat.completions.create(**kwargs)
    content = response.choices[0].message.content
    return json.loads(content) if structured else _parse_freeform(content, categories)


# --- Anthropic ---

def _call_anthropic(query, system_prompt, categories, schema_descriptions, cot_field, model_config,
                    api_key, user_prefix="", structured=True) -> dict:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)

    system = system_prompt if structured else system_prompt + prompts.freeform_instruction(categories)
    kwargs: dict = {
        "model": model_config["id"],
        "max_tokens": 2048,
        "system": system,
        "messages": [{"role": "user", "content": _user_content(query, user_prefix)}],
    }
    if structured:
        input_schema = _output_schema(categories, schema_descriptions, cot_field)
        input_schema.pop("additionalProperties", None)  # not supported in Anthropic tool schemas
        kwargs["tools"] = [{
            "name": "classify",
            "description": prompts.SINGLE_TOOL_DESCRIPTION,
            "input_schema": input_schema,
        }]
        kwargs["tool_choice"] = {"type": "tool", "name": "classify"}

    _apply_anthropic_thinking(kwargs, model_config)

    response = client.messages.create(**kwargs)
    if structured:
        tool_block = next(b for b in response.content if b.type == "tool_use")
        return tool_block.input
    text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
    return _parse_freeform(text, categories)
