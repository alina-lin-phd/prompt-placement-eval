"""Integration test: verify API access for every model entry in config.yaml.

Requires OPENAI_API_KEY and/or ANTHROPIC_API_KEY in .env and network access.

Run from the project root:
  poetry run python -m unittest tests.test_model_access -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from classify import _EFFORT_MODELS, _apply_anthropic_thinking
from config import load_api_keys, load_config


def model_label(model_config: dict) -> str:
    reasoning = model_config.get("reasoning") or model_config.get("thinking", "none")
    return f"{model_config['id']} (reasoning={reasoning})"


def ping_openai(model_config: dict, api_key: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    reasoning = model_config.get("reasoning", "none")
    reasoning_on = bool(reasoning and reasoning != "none")
    kwargs: dict = {
        "model": model_config["id"],
        "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
        "max_completion_tokens": 1024 if reasoning_on else 16,
    }
    if reasoning_on:
        kwargs["reasoning_effort"] = reasoning

    response = client.chat.completions.create(**kwargs)
    content = (response.choices[0].message.content or "").strip()
    if content:
        return content
    # Reasoning models may spend the budget internally; a completed call still proves access.
    if response.choices[0].finish_reason in ("stop", "length"):
        return "ok"
    raise AssertionError(f"empty response (finish_reason={response.choices[0].finish_reason!r})")


def ping_anthropic(model_config: dict, api_key: str) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    kwargs: dict = {
        "model": model_config["id"],
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
    }
    _apply_anthropic_thinking(kwargs, model_config)

    response = client.messages.create(**kwargs)
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    if text:
        return text
    # Thinking blocks may consume the visible reply; a completed call still proves access.
    if response.stop_reason in ("end_turn", "max_tokens"):
        return "ok"
    raise AssertionError(f"empty response (stop_reason={response.stop_reason!r})")


def ping_model(model_config: dict, api_keys: dict[str, str]) -> str:
    provider = model_config["provider"]
    api_key = api_keys.get(provider, "")
    if not api_key:
        raise unittest.SkipTest(f"Missing API key for provider={provider!r}")
    if provider == "openai":
        return ping_openai(model_config, api_key)
    if provider == "anthropic":
        return ping_anthropic(model_config, api_key)
    raise ValueError(f"Unknown provider: {provider!r}")


def check_model(model_config: dict, api_keys: dict[str, str]) -> tuple[str, str]:
    """Return (status, detail) where status is 'ok', 'skip', or 'fail'."""
    try:
        response = ping_model(model_config, api_keys)
        return "ok", response[:50].replace("\n", " ")
    except unittest.SkipTest as e:
        return "skip", str(e)
    except Exception as e:
        return "fail", f"{type(e).__name__}: {e}"


_SYMBOL = {"ok": "OK  ", "skip": "SKIP", "fail": "FAIL"}


def run_summary(config: dict | None = None, api_keys: dict | None = None) -> dict[str, int]:
    """Ping every configured model and print a per-model access line. Returns status counts."""
    config = config or load_config()
    api_keys = api_keys if api_keys is not None else load_api_keys()

    print(f"\nModel access check ({len(config['models'])} models)")
    print("=" * 72)
    counts = {"ok": 0, "skip": 0, "fail": 0}
    for model_config in config["models"]:
        status, detail = check_model(model_config, api_keys)
        counts[status] += 1
        print(f"  [{_SYMBOL[status]}] {model_label(model_config):<46} {detail}")
    print("=" * 72)
    print(f"  ok={counts['ok']}  skip={counts['skip']}  fail={counts['fail']}\n")
    return counts


class TestModelAccess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.api_keys = load_api_keys()

    def test_all_configured_models_are_accessible(self):
        failures = []
        for model_config in self.config["models"]:
            label = model_label(model_config)
            status, detail = check_model(model_config, self.api_keys)
            print(f"  [{_SYMBOL[status]}] {label:<46} {detail}")
            if status == "fail":
                failures.append(f"{label} ({detail})")
        if failures:
            self.fail(f"{len(failures)} model(s) inaccessible: " + "; ".join(failures))


if __name__ == "__main__":
    # Default: print a per-model OK/SKIP/FAIL summary (exit 1 if any failed).
    # Use `--unittest` (or `python -m unittest tests.test_model_access`) for the test runner.
    if "--unittest" in sys.argv:
        sys.argv.remove("--unittest")
        unittest.main()
    else:
        result = run_summary()
        sys.exit(1 if result["fail"] else 0)
