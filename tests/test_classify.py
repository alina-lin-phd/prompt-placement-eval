"""Unit tests for src/classify.py.

All pure functions are tested directly. Provider-calling functions are tested with
mocks so no network access or API key is required.

Run from the project root:
  poetry run python -m unittest tests.test_classify -v
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from classify import (
    _EFFORT_MODELS,
    _apply_anthropic_thinking,
    _category_description,
    _multi_field_schema,
    _output_schema,
    _parse_freeform,
    _user_content,
    classify,
    classify_multi,
)


class TestUserContent(unittest.TestCase):
    def test_no_prefix_returns_query_unchanged(self):
        self.assertEqual(_user_content("hello", ""), "hello")

    def test_with_prefix_inserts_blank_line(self):
        self.assertEqual(_user_content("hello", "Definitions:"), "Definitions:\n\nhello")


class TestParseFreeform(unittest.TestCase):
    CATS = ["Positive", "Negative", "Neutral"]

    def test_exact_match_case_insensitive(self):
        self.assertEqual(_parse_freeform("positive", self.CATS), {"category": "Positive"})

    def test_exact_match_strips_trailing_period(self):
        self.assertEqual(_parse_freeform("Negative.", self.CATS), {"category": "Negative"})

    def test_exact_match_strips_quotes(self):
        self.assertEqual(_parse_freeform('"Neutral"', self.CATS), {"category": "Neutral"})

    def test_exact_match_strips_surrounding_whitespace(self):
        self.assertEqual(_parse_freeform("  Positive  ", self.CATS), {"category": "Positive"})

    def test_substring_fallback_finds_label_in_prose(self):
        self.assertEqual(
            _parse_freeform("The sentiment here is clearly Positive overall.", self.CATS),
            {"category": "Positive"},
        )

    def test_unmatched_text_returned_as_is(self):
        result = _parse_freeform("something_completely_different", self.CATS)
        self.assertEqual(result, {"category": "something_completely_different"})

    def test_exact_match_wins_before_substring_scan(self):
        # "Positive" both equals the cleaned text and is a substring; exact should win.
        self.assertEqual(_parse_freeform("Positive", self.CATS), {"category": "Positive"})

    def test_first_matching_category_wins_in_substring_scan(self):
        # Both Positive and Negative appear; Positive is first in CATS.
        result = _parse_freeform("Could be Positive or Negative", self.CATS)
        self.assertEqual(result["category"], "Positive")


class TestApplyAnthropicThinking(unittest.TestCase):
    def _model(self, model_id: str, thinking: str = "none") -> dict:
        return {"id": model_id, "provider": "anthropic", "thinking": thinking}

    # --- no thinking ---
    def test_thinking_none_sets_temperature_zero_for_old_model(self):
        kwargs: dict = {}
        _apply_anthropic_thinking(kwargs, self._model("claude-3-opus", "none"))
        self.assertEqual(kwargs, {"temperature": 0})

    def test_thinking_none_does_not_set_temperature_for_effort_model(self):
        # Effort-capable models deprecate the temperature parameter.
        kwargs: dict = {}
        _apply_anthropic_thinking(kwargs, self._model("claude-opus-4-8", "none"))
        self.assertNotIn("temperature", kwargs)

    def test_thinking_empty_string_does_not_set_temperature_for_effort_model(self):
        kwargs: dict = {}
        _apply_anthropic_thinking(kwargs, self._model("claude-opus-4-8", ""))
        self.assertNotIn("temperature", kwargs)

    def test_thinking_missing_from_config_does_not_set_temperature_for_effort_model(self):
        kwargs: dict = {}
        _apply_anthropic_thinking(kwargs, {"id": "claude-opus-4-8", "provider": "anthropic"})
        self.assertNotIn("temperature", kwargs)

    # --- effort-capable models ---
    def test_effort_model_sets_adaptive_thinking(self):
        for model_id in _EFFORT_MODELS:
            with self.subTest(model_id=model_id):
                kwargs: dict = {}
                _apply_anthropic_thinking(kwargs, self._model(model_id, "medium"))
                self.assertEqual(kwargs["thinking"], {"type": "adaptive"})

    def test_effort_model_passes_level_to_output_config(self):
        for level in ("low", "medium", "high"):
            with self.subTest(level=level):
                kwargs: dict = {}
                _apply_anthropic_thinking(kwargs, self._model("claude-opus-4-8", level))
                self.assertEqual(kwargs["output_config"], {"effort": level})

    def test_effort_model_does_not_set_temperature(self):
        kwargs: dict = {}
        _apply_anthropic_thinking(kwargs, self._model("claude-opus-4-8", "medium"))
        self.assertNotIn("temperature", kwargs)

    def test_effort_model_raises_max_tokens_to_floor(self):
        kwargs: dict = {"max_tokens": 512}
        _apply_anthropic_thinking(kwargs, self._model("claude-sonnet-4-6", "medium"))
        self.assertEqual(kwargs["max_tokens"], 8192)

    def test_effort_model_preserves_larger_existing_max_tokens(self):
        kwargs: dict = {"max_tokens": 16384}
        _apply_anthropic_thinking(kwargs, self._model("claude-opus-4-7", "medium"))
        self.assertEqual(kwargs["max_tokens"], 16384)

    # --- budget_tokens models (older) ---
    def test_old_model_medium_uses_budget_tokens_8000(self):
        kwargs: dict = {}
        _apply_anthropic_thinking(kwargs, self._model("claude-3-5-sonnet", "medium"))
        self.assertEqual(kwargs["thinking"], {"type": "enabled", "budget_tokens": 8000})
        self.assertEqual(kwargs["max_tokens"], 8000 + 1024)

    def test_old_model_low_uses_budget_tokens_2000(self):
        kwargs: dict = {}
        _apply_anthropic_thinking(kwargs, self._model("claude-3-opus", "low"))
        self.assertEqual(kwargs["thinking"]["budget_tokens"], 2000)
        self.assertEqual(kwargs["max_tokens"], 2000 + 1024)

    def test_old_model_high_uses_budget_tokens_16000(self):
        kwargs: dict = {}
        _apply_anthropic_thinking(kwargs, self._model("claude-3-opus", "high"))
        self.assertEqual(kwargs["thinking"]["budget_tokens"], 16000)
        self.assertEqual(kwargs["max_tokens"], 16000 + 1024)

    def test_old_model_unknown_level_defaults_to_medium_budget(self):
        kwargs: dict = {}
        _apply_anthropic_thinking(kwargs, self._model("claude-3-opus", "extreme"))
        self.assertEqual(kwargs["thinking"]["budget_tokens"], 8000)


class TestCategoryDescription(unittest.TestCase):
    def test_builds_description_lines_for_present_categories(self):
        cats = ["A", "B", "C"]
        descs = {"A": "desc A", "C": "desc C"}
        result = _category_description(cats, descs)
        self.assertIn("- A: desc A", result)
        self.assertIn("- C: desc C", result)
        self.assertNotIn("B", result)

    def test_preserves_category_declaration_order(self):
        cats = ["First", "Second", "Third"]
        descs = {"First": "f", "Second": "s", "Third": "t"}
        lines = _category_description(cats, descs).split("\n")
        self.assertTrue(lines[0].startswith("- First"))
        self.assertTrue(lines[1].startswith("- Second"))
        self.assertTrue(lines[2].startswith("- Third"))

    def test_empty_descriptions_returns_empty_string(self):
        result = _category_description(["A", "B"], {})
        self.assertEqual(result, "")


class TestOutputSchema(unittest.TestCase):
    CATS = ["Alpha", "Beta"]

    def test_basic_schema_shape(self):
        schema = _output_schema(self.CATS, None, False)
        self.assertEqual(schema["type"], "object")
        self.assertIn("category", schema["properties"])
        self.assertFalse(schema["additionalProperties"])

    def test_no_cot_field_only_requires_category(self):
        schema = _output_schema(self.CATS, None, False)
        self.assertEqual(schema["required"], ["category"])
        self.assertNotIn("reasoning", schema["properties"])

    def test_cot_field_prepends_reasoning_in_required(self):
        schema = _output_schema(self.CATS, None, True)
        self.assertIn("reasoning", schema["properties"])
        self.assertEqual(schema["required"], ["reasoning", "category"])

    def test_category_enum_matches_input(self):
        schema = _output_schema(self.CATS, None, False)
        self.assertEqual(schema["properties"]["category"]["enum"], self.CATS)

    def test_schema_descriptions_added_to_category_prop(self):
        descs = {"Alpha": "definition of alpha", "Beta": "definition of beta"}
        schema = _output_schema(self.CATS, descs, False)
        desc = schema["properties"]["category"]["description"]
        self.assertIn("Alpha", desc)
        self.assertIn("Beta", desc)

    def test_no_schema_descriptions_leaves_no_description_key(self):
        schema = _output_schema(self.CATS, None, False)
        self.assertNotIn("description", schema["properties"]["category"])


class TestMultiFieldSchema(unittest.TestCase):
    FIELDS = {
        "sentiment": {"enum": ["positive", "negative"]},
        "tone": {"enum": ["formal", "casual"]},
    }

    def test_basic_structure(self):
        schema = _multi_field_schema(self.FIELDS, None)
        self.assertEqual(schema["type"], "object")
        self.assertIn("sentiment", schema["properties"])
        self.assertIn("tone", schema["properties"])
        self.assertFalse(schema["additionalProperties"])

    def test_required_matches_field_keys(self):
        schema = _multi_field_schema(self.FIELDS, None)
        self.assertEqual(set(schema["required"]), {"sentiment", "tone"})

    def test_enum_values_preserved(self):
        schema = _multi_field_schema(self.FIELDS, None)
        self.assertEqual(schema["properties"]["sentiment"]["enum"], ["positive", "negative"])
        self.assertEqual(schema["properties"]["tone"]["enum"], ["formal", "casual"])

    def test_schema_descriptions_embedded_per_field(self):
        descs = {"sentiment": "positive or negative valence"}
        schema = _multi_field_schema(self.FIELDS, descs)
        self.assertEqual(schema["properties"]["sentiment"]["description"], "positive or negative valence")
        self.assertNotIn("description", schema["properties"]["tone"])

    def test_no_schema_descriptions_no_description_keys(self):
        schema = _multi_field_schema(self.FIELDS, None)
        self.assertNotIn("description", schema["properties"]["sentiment"])
        self.assertNotIn("description", schema["properties"]["tone"])


class TestClassifyDispatch(unittest.TestCase):
    """classify() routes to the correct provider backend."""

    CATS = ["X", "Y"]
    QUERY = "test input"
    SYSTEM = "Classify."
    OPENAI_CONFIG = {"provider": "openai", "id": "gpt-4o", "reasoning": "none"}
    ANTHROPIC_CONFIG = {"provider": "anthropic", "id": "claude-haiku-4-5", "thinking": "none"}
    KEYS = {"openai": "sk-fake", "anthropic": "sk-ant-fake"}

    def test_openai_provider_calls_openai_backend(self):
        expected = {"category": "X"}
        with patch("classify._call_openai", return_value=expected) as mock:
            result = classify(self.QUERY, self.SYSTEM, self.CATS, None, False, self.OPENAI_CONFIG, self.KEYS)
        mock.assert_called_once()
        self.assertEqual(result, expected)

    def test_anthropic_provider_calls_anthropic_backend(self):
        expected = {"category": "Y"}
        with patch("classify._call_anthropic", return_value=expected) as mock:
            result = classify(self.QUERY, self.SYSTEM, self.CATS, None, False, self.ANTHROPIC_CONFIG, self.KEYS)
        mock.assert_called_once()
        self.assertEqual(result, expected)

    def test_unknown_provider_raises_value_error(self):
        bad_config = {"provider": "mystery", "id": "model-x"}
        with self.assertRaises(ValueError):
            classify(self.QUERY, self.SYSTEM, self.CATS, None, False, bad_config, self.KEYS)

    def test_user_prefix_forwarded_to_backend(self):
        with patch("classify._call_openai", return_value={"category": "X"}) as mock:
            classify(self.QUERY, self.SYSTEM, self.CATS, None, False, self.OPENAI_CONFIG, self.KEYS,
                     user_prefix="Definitions:")
        args = mock.call_args[0]
        self.assertIn("Definitions:", args)

    def test_structured_false_forwarded_to_backend(self):
        with patch("classify._call_anthropic", return_value={"category": "Y"}) as mock:
            classify(self.QUERY, self.SYSTEM, self.CATS, None, False, self.ANTHROPIC_CONFIG, self.KEYS,
                     structured=False)
        args = mock.call_args[0]
        self.assertIn(False, args)

    def test_openai_api_key_extracted_from_keys(self):
        with patch("classify._call_openai", return_value={"category": "X"}) as mock:
            classify(self.QUERY, self.SYSTEM, self.CATS, None, False, self.OPENAI_CONFIG, self.KEYS)
        args = mock.call_args[0]
        self.assertIn("sk-fake", args)

    def test_anthropic_api_key_extracted_from_keys(self):
        with patch("classify._call_anthropic", return_value={"category": "Y"}) as mock:
            classify(self.QUERY, self.SYSTEM, self.CATS, None, False, self.ANTHROPIC_CONFIG, self.KEYS)
        args = mock.call_args[0]
        self.assertIn("sk-ant-fake", args)


class TestClassifyMultiDispatch(unittest.TestCase):
    """classify_multi() routes to the correct provider backend."""

    FIELDS = {"label": {"enum": ["a", "b"]}}
    QUERY = "test"
    SYSTEM = "Classify."
    OPENAI_CONFIG = {"provider": "openai", "id": "gpt-4o", "reasoning": "none"}
    ANTHROPIC_CONFIG = {"provider": "anthropic", "id": "claude-haiku-4-5", "thinking": "none"}
    KEYS = {"openai": "sk-fake", "anthropic": "sk-ant-fake"}

    def test_openai_multi_dispatch(self):
        expected = {"label": "a"}
        with patch("classify._call_openai_multi", return_value=expected) as mock:
            result = classify_multi(self.QUERY, self.SYSTEM, self.FIELDS, None, self.OPENAI_CONFIG, self.KEYS)
        mock.assert_called_once()
        self.assertEqual(result, expected)

    def test_anthropic_multi_dispatch(self):
        expected = {"label": "b"}
        with patch("classify._call_anthropic_multi", return_value=expected) as mock:
            result = classify_multi(self.QUERY, self.SYSTEM, self.FIELDS, None, self.ANTHROPIC_CONFIG, self.KEYS)
        mock.assert_called_once()
        self.assertEqual(result, expected)

    def test_unknown_provider_raises_value_error(self):
        with self.assertRaises(ValueError):
            classify_multi(self.QUERY, self.SYSTEM, self.FIELDS, None,
                           {"provider": "unknown", "id": "x"}, self.KEYS)

    def test_schema_descriptions_forwarded(self):
        descs = {"label": "the label to pick"}
        with patch("classify._call_anthropic_multi", return_value={"label": "a"}) as mock:
            classify_multi(self.QUERY, self.SYSTEM, self.FIELDS, descs, self.ANTHROPIC_CONFIG, self.KEYS)
        args = mock.call_args[0]
        self.assertIn(descs, args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
