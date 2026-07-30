#!/usr/bin/env python3
"""
Usage (run from the prompt_placement_eval/ directory):

  # Run both conditions (placement/conflict, then the CoT schema intervention)
  # on the claim_order taxonomy for all ten model configurations
  python src/cli.py

  # Run a specific hypothesis and a subset of models
  python src/cli.py --hypothesis h1 --models gpt-5.5

  # List available taxonomies and models
  python src/cli.py --list

This is the trimmed harness for "Your Prompt Is Not the Only Prompt": it only
retains h1 (placement + conflict probe, Tables 1-2) and h2 (schema structure
intervention, Table 3) on the claim_order taxonomy. The broader multi-hypothesis
project (H3 base-rate-prior diagnostics, H4 task-mode-shift, H5 multi-field
experiments, and additional taxonomies) lives in the original
structural_output_experiment project and is not part of this paper's release.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import load_all_taxonomies, load_api_keys, load_config
from report import (
    display_label,
    print_results,
    save_json,
    save_markdown,
)
from score import aggregate_repeats
from tests import h1_salience, h2_timing

try:
    from progress import DualPaneProgress, model_key, _RICH_AVAILABLE
    from runner import suppress_tqdm, set_progress_cb
except ImportError:
    _RICH_AVAILABLE = False

HYPOTHESIS_MODULES = {
    "h1": h1_salience,  # placement experiment + conflict probe (Tables 1-2)
    "h2": h2_timing,    # schema structure intervention (Table 3)
}

MULTI_FIELD_HYPOTHESES: set[str] = set()


def parse_args():
    parser = argparse.ArgumentParser(description="Run structured output hypothesis experiments")
    parser.add_argument("--hypothesis", nargs="+", default=["all"],
                        help="Hypotheses to run: h1 h2 h3 h4 or all (default: all)")
    parser.add_argument("--taxonomy", nargs="+", default=["all"],
                        help="Taxonomy file stems to use, or all (default: all)")
    parser.add_argument("--models", nargs="+", default=["all"],
                        help="Model IDs to run, or all (default: all)")
    parser.add_argument("--config", default="config.yaml",
                        help="Path to config.yaml (default: config.yaml)")
    parser.add_argument("--workers", type=int, default=10,
                        help="Number of parallel labeling calls (default: 10)")
    parser.add_argument("--repeats", type=int, default=5,
                        help="Repeat each condition N times; report mean +/- SE (default: 5)")
    parser.add_argument("--list", action="store_true",
                        help="List available taxonomies and models, then exit")
    return parser.parse_args()


def resolve(requested: list[str], available: list[str], label: str) -> list[str]:
    if "all" in requested:
        return available
    unknown = set(requested) - set(available)
    if unknown:
        print(f"[warn] Unknown {label}: {', '.join(sorted(unknown))}. Available: {', '.join(available)}")
    return [x for x in requested if x in available]


def model_label(m: dict) -> str:
    reasoning = m.get("reasoning") or m.get("thinking", "none")
    return f"{m['id']} (reasoning={reasoning})"


def run_one(hypothesis: str, taxonomy_key: str, taxonomy: dict, model_config: dict, api_keys: dict,
            workers: int, repeats: int, update_cb=None) -> dict | None:
    allowed = taxonomy.get("run_hypotheses", list(HYPOTHESIS_MODULES.keys()))
    if hypothesis not in allowed:
        return None

    test_cases_path = taxonomy["test_cases"]
    if not Path(test_cases_path).exists():
        raise FileNotFoundError(f"Test cases not found: {test_cases_path}")

    module = HYPOTHESIS_MODULES[hypothesis]
    primary_key = "overall_accuracy" if hypothesis in MULTI_FIELD_HYPOTHESES else "accuracy"

    if hypothesis == "h5_independent":
        # At temperature 0 plain repeats are wasted (deterministic). Spend the --repeats budget on
        # field-order PERMUTATIONS instead: one run() that pools N orderings into honest position
        # and base-8 metrics. repeats=1 => structural block layout only (cheapest, 3 loads x 3
        # conditions x n queries); each extra repeat adds a random reshuffle at +1x that cost.
        if update_cb:
            update_cb(f"{max(1, repeats)} permutations")
        repeat_results = [module.run(taxonomy, test_cases_path, model_config, api_keys,
                                     workers, permutations=max(1, repeats))]
    else:
        total = max(1, repeats)
        repeat_results = []
        for i in range(total):
            if update_cb:
                update_cb(f"repeat {i + 1}/{total}")
            repeat_results.append(module.run(taxonomy, test_cases_path, model_config, api_keys, workers))
    condition_results = aggregate_repeats(repeat_results, primary_key)

    return {
        "model_id": model_config["id"],
        "reasoning": model_config.get("reasoning") or model_config.get("thinking", "none"),
        "repeats": max(1, repeats),
        "conditions": condition_results,
        # full per-repeat detail (every run's predictions and scores) for reproducibility
        "all_repeats": repeat_results,
    }


def _resolve_models(requested: list[str], all_models: list[dict]) -> list[dict]:
    """Filter config models by --models tokens.

    Each token is either:
      - "all"           → all models
      - "gpt-5.5"       → all entries with that model id
      - "gpt-5.5:none"  → only the entry with that id AND reasoning/thinking == none
    """
    if "all" in requested:
        return all_models

    def _reasoning(m: dict) -> str:
        return m.get("reasoning") or m.get("thinking") or "none"

    selected = []
    seen_keys = set()
    for token in requested:
        if ":" in token:
            model_id, level = token.split(":", 1)
            matches = [m for m in all_models if m["id"] == model_id and _reasoning(m) == level]
        else:
            matches = [m for m in all_models if m["id"] == token]
        if not matches:
            print(f"[warn] No config entry found for --models {token!r}")
        for m in matches:
            k = (m["id"], _reasoning(m))
            if k not in seen_keys:
                seen_keys.add(k)
                selected.append(m)
    return selected


def _run_group(
    models: list[dict],
    hypothesis: str,
    taxonomy_key: str,
    taxonomy: dict,
    api_keys: dict,
    workers: int,
    repeats: int,
    prog: "DualPaneProgress",
) -> list[dict]:
    """Run all models for one provider sequentially, updating the progress display."""
    results = []
    for model_config in models:
        key = model_key(model_config)
        prog.start(key)
        set_progress_cb(lambda desc, done, total, k=key: prog.update_detail(k, f"{desc}  {done}/{total}"))
        try:
            result = run_one(hypothesis, taxonomy_key, taxonomy, model_config, api_keys, workers, repeats,
                             update_cb=lambda detail, k=key: prog.update_detail(k, detail))
            prog.finish(key)
            if result:
                results.append(result)
        except Exception as e:
            prog.finish(key, error=f"{type(e).__name__}: {e}")
        finally:
            set_progress_cb(None)
    return results


def main():
    args = parse_args()
    config = load_config(args.config)
    taxonomies = load_all_taxonomies(config)
    api_keys = load_api_keys()
    output_dir = config["reports"]["output_dir"]

    if args.list:
        print("Taxonomies:", ", ".join(taxonomies))
        print("Models:    ", ", ".join(m["id"] for m in config["models"]))
        return

    selected_hypotheses = resolve(args.hypothesis, list(HYPOTHESIS_MODULES.keys()), "hypothesis")
    selected_taxonomies = resolve(args.taxonomy, list(taxonomies.keys()), "taxonomy")

    selected_models = _resolve_models(args.models, config["models"])

    if not selected_models:
        print("No models selected. Use --list to see available models.")
        sys.exit(1)

    for hypothesis in selected_hypotheses:
        for taxonomy_key in selected_taxonomies:
            taxonomy = taxonomies[taxonomy_key]
            allowed = taxonomy.get("run_hypotheses", list(HYPOTHESIS_MODULES.keys()))
            if hypothesis not in allowed:
                print(f"[skip] {display_label(hypothesis)} not in run_hypotheses for taxonomy={taxonomy_key}")
                continue

            n = len(selected_models)
            print(f"\n▶ {display_label(hypothesis)} | {taxonomy_key} | {args.repeats}x repeats | {n} model{'s' if n != 1 else ''}")

            model_results: list[dict] = []

            if _RICH_AVAILABLE:
                # Group models by provider; each group runs sequentially within its own thread.
                # OpenAI and Anthropic groups run concurrently, shown in side-by-side panels.
                by_provider: dict[str, list[dict]] = {}
                for m in selected_models:
                    by_provider.setdefault(m.get("provider", "other"), []).append(m)

                prog = DualPaneProgress()
                for m in selected_models:
                    prog.register(m)

                suppress_tqdm(True)
                try:
                    with prog.live():
                        with ThreadPoolExecutor(max_workers=len(by_provider)) as pool:
                            futures = {
                                pool.submit(
                                    _run_group, models, hypothesis, taxonomy_key,
                                    taxonomy, api_keys, args.workers, args.repeats, prog,
                                ): provider
                                for provider, models in by_provider.items()
                            }
                            for fut in as_completed(futures):
                                model_results.extend(fut.result())
                finally:
                    suppress_tqdm(False)

            else:
                # Fallback: sequential with tqdm progress bars (original behavior).
                conditions = getattr(HYPOTHESIS_MODULES[hypothesis], "CONDITIONS", [])
                for model_config in selected_models:
                    label = model_label(model_config)
                    subtasks = f"{len(conditions)} subtasks: {', '.join(conditions)}" if conditions else ""
                    print(f"  {label}")
                    if subtasks:
                        print(f"    {subtasks}")
                    try:
                        result = run_one(hypothesis, taxonomy_key, taxonomy, model_config, api_keys,
                                         args.workers, args.repeats)
                        if result:
                            model_results.append(result)
                    except Exception as e:
                        print(f"  [error] {e}")
                        continue

            if not model_results:
                continue

            results = {
                "hypothesis": hypothesis,
                "taxonomy": taxonomy_key,
                "run_at": datetime.now().isoformat(),
                "results": model_results,
            }

            print_results(results)
            save_json(results, output_dir)
            save_markdown(results, output_dir)


if __name__ == "__main__":
    main()
