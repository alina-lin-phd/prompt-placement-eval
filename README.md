# prompt-placement-eval

Evaluation harness for **"Your Prompt Is Not the Only Prompt: How Much Do LLMs Weight Structured-Output Schema Descriptions?"**

## TL;DR

Structured-output schemas aren't passive metadata — the `description` field is a second instruction channel, and how much weight a model gives it relative to the system prompt is model-specific and has to be measured, not assumed.

- **Placement matters, but only for some models.** GPT-4.1 and GPT-5.4 under-use the schema: moving definitions there from the system prompt costs them 11–13 accuracy points.
- **The bigger risk runs the other way.** Claude Haiku 4.5, Sonnet 4.6, Opus 4.8, and GPT-5.5 weight the schema fully — a wrong schema description overrides a correct prompt and costs them 5–45 points. Claude Haiku 4.5 falls from 52.5% to 7%.
- **No model shows both failure modes.** This is consistent with a single per-model "schema weight" parameter, not two unrelated bugs.
- **Restructuring the schema beats repositioning it.** Adding a required reasoning field before the label field recovers 14–24 points regardless of which failure mode a model has — a bigger effect than the placement penalty it's fixing.
- **Practical upshot:** use the system prompt as the safe default, keep one source of truth between prompt and schema, and measure your specific model — with a cheap two-condition diagnostic — before trusting either channel blindly.

## Paper

Preprint (Google Drive, temporary — arXiv endorsement pending): [https://drive.google.com/file/d/1HlwsjvaH7r6Pl_5MjF1eCOlJFWGI1D-j/view?usp=share_link](https://drive.google.com/file/d/1HlwsjvaH7r6Pl_5MjF1eCOlJFWGI1D-j/view?usp=share_link)

Once posted to arXiv, this link will be replaced and full citation details added below.

## What this repo measures

Structured output lets a model populate a JSON schema instead of writing free-form text. Each schema field can carry a `description`, and in practice teams put category definitions and behavioral rules there as often as in the system prompt. This harness measures, per model, how much weight that `description` field actually carries relative to the prompt — including what happens when the two disagree — on a controlled classification task with nonce category labels.

Two experiments ship here:

- **`h1` — placement + conflict probe.** Moves byte-identical category definitions between the system prompt, user prompt, and schema description, then measures what happens when the schema and prompt are made to disagree. (Tables 1–2 in the paper.)
- **`h2` — schema structure intervention.** Adds a required reasoning field ordered before the label field inside the schema, and measures the recovery. (Table 3 in the paper.)

## Requirements

- Python 3.10+
- [Poetry](https://python-poetry.org/) for dependency management
- API keys for OpenAI and/or Anthropic (only needed for the providers whose models you actually run)

## Setup

```bash
poetry install
cp .env.example .env
# then edit .env and fill in:
#   OPENAI_API_KEY=...
#   ANTHROPIC_API_KEY=...
```

## Usage

Run everything from the repo root.

```bash
# List available taxonomies and model configurations
poetry run python src/cli.py --list

# Run both experiments (h1, h2) on all ten model configurations
poetry run python src/cli.py

# Run one experiment on a subset of models
poetry run python src/cli.py --hypothesis h1 --models gpt-5.5 claude-sonnet-4-6

# Pin a specific reasoning/thinking setting with model:level
poetry run python src/cli.py --models gpt-5.5:medium claude-sonnet-4-6:none

# Control repeats and parallel workers (default: 5 repeats, 10 workers)
poetry run python src/cli.py --repeats 5 --workers 10
```

Results are written to `reports/` as both JSON (full per-repeat predictions and confusion matrices) and Markdown (formatted summary tables), timestamped per run.

## Project layout

```
src/
  cli.py           entry point (see --help for all flags)
  classify.py      builds and sends one structured-output classification call
  config.py        loads config.yaml, taxonomies/, and API keys from .env
  prompts.py        system/user prompt and schema construction per condition
  runner.py        parallel request execution
  score.py         accuracy, repeat SE, binomial SE, aggregation across repeats
  report.py        console output + JSON/Markdown report writers
  progress.py      live progress display
  tests/
    h1_salience.py  placement + conflict conditions (labels_only, schema_only,
                     system_prompt_only, user_prompt, position/format variants,
                     conflicting)
    h2_timing.py    schema_only vs. schema_only + leading CoT field

taxonomies/
  claim_order.yaml  task definition: category descriptions + which hypotheses
                     this taxonomy runs (run_hypotheses: [h1, h2])

test_cases/
  claim_order.csv   48-item evaluation set (12 per category), ground truth included

tests/
  test_classify.py       unit tests for prompt/schema construction
  test_model_access.py   sanity checks for model config resolution

config.yaml          the ten model configurations evaluated in the paper
```

## Adding a taxonomy or model

- **New taxonomy:** drop a `.yaml` file into `taxonomies/` with `name`, `task_description`, `categories`, `test_cases` (path to a CSV with `query`/`label` columns), and `run_hypotheses` (which of `h1`/`h2` apply). It's picked up automatically — no code changes needed.
- **New model:** add an entry to `config.yaml` under `models`. Use `reasoning`/`thinking` to pin a setting, or omit it for the provider's default.

## Tests

```bash
poetry run pytest tests/
```

## Scope note

This repo contains only the code and data behind the published results (H1/H2 on the `claim_order` taxonomy). The broader research project also included base-rate-prior diagnostics (H3) and multi-field placement experiments (H5) on additional taxonomies; those aren't part of this paper's claims and aren't included here.

## Citation

A preprint is in preparation. Citation details will be added here once it's posted to arXiv.

## License

MIT — see [LICENSE](LICENSE).
