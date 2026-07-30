import json
from datetime import datetime
from pathlib import Path

import stats


def display_label(hypothesis: str) -> str:
    """Friendly title for a hypothesis key. H5 arms (h5_independent, h5_conditional) read as
    'H5 (independent)' / 'H5 (conditional)'; plain keys like h1 read as 'H1'."""
    base, _, arm = hypothesis.partition("_")
    return f"{base.upper()} ({arm})" if arm else base.upper()


def _condition_rows(conditions: dict) -> list[tuple]:
    """(condition, overall, base8|None, binomial_se) per condition, in run order."""
    rows = []
    for cond, s in conditions.items():
        rows.append((cond, s.get("mean", s["overall_accuracy"]), s.get("base8_accuracy"),
                     s.get("binomial_se", 0.0)))
    return rows


def _decomposition_md(decomps: list[dict], metrics: tuple[str, ...] = ("base8", "all")) -> list[str]:
    """Markdown tables for the H5 condition contrasts, one table per decomposition, both metrics."""
    sample = next(iter(decomps[0]["rows"][0]["by_metric"].values()))
    out = ["", f"## H5 contrasts (bootstrap clustered by query, B={sample['B']}, n={sample['n_queries']})", ""]
    header = "| Contrast | " + " | ".join(f"{m} gap | {m} 95% CI | {m} p" for m in metrics) + " |"
    sep = "|---|" + "|".join(["---"] * (3 * len(metrics))) + "|"
    for d in decomps:
        out += [f"### {d['title']}", "", header, sep]
        for row in d["rows"]:
            cells = []
            for m in metrics:
                r = row["by_metric"].get(m)
                if r:
                    lo, hi = r["ci"]
                    cells += [f"{r['gap']:+.1%}", f"[{lo:+.1%}, {hi:+.1%}]", f"{r['p']:.2f}"]
                else:
                    cells += ["—", "—", "—"]
            out.append(f"| {row['note']} | " + " | ".join(cells) + " |")
        out.append("")
    return out


def print_results_multi(results: dict):
    """Terminal output for multi-field (H5) results."""
    hyp = display_label(results["hypothesis"])
    tax = results["taxonomy"]
    print(f"\n{'='*65}")
    print(f"  Hypothesis: {hyp}  |  Taxonomy: {tax}")
    print(f"{'='*65}")
    for model_result in results["results"]:
        reasoning = model_result.get("reasoning") or model_result.get("thinking", "none")
        repeats = model_result.get("repeats", 1)
        print(f"\n  Model: {model_result['model_id']}  (reasoning={reasoning})  [{repeats}x]")
        for condition, scores in model_result["conditions"].items():
            mean = scores.get("mean", scores["overall_accuracy"])
            n = scores["n"]
            bse = scores.get("binomial_se", 0.0)
            base8 = scores.get("base8_accuracy")
            head = f"    {condition:<24}  overall={mean:.2%}"
            if base8 is not None:
                head += f"  base8={base8:.2%}"
            head += f"  binom={bse:.2%}  n={n}"
            if "n_permutations" in scores:
                head += f"  perms={scores['n_permutations']}"
            print(head)
            # concept-level accuracy (pooled over a concept's rotated copies) when available,
            # else the raw per-field table
            concept_acc = scores.get("per_concept_accuracy") or scores.get("per_field_accuracy", {})
            for name, acc in concept_acc.items():
                print(f"      {name:<24}  acc={acc:.2%}")

        decomps = stats.h5_decompositions(model_result)
        if decomps:
            print()
            print(f"    {'Condition':<26}{'overall':>9}{'base8':>9}{'binom':>8}")
            for cond, ov, b8, bse in _condition_rows(model_result["conditions"]):
                b8s = f"{b8:.1%}" if b8 is not None else "—"
                print(f"    {cond:<26}{ov:>9.1%}{b8s:>9}{bse:>8.1%}")
            print()
            for line in stats.format_decompositions(decomps):
                print(f"    {line}")


def save_markdown_multi(results: dict, output_dir: str) -> Path:
    """Save multi-field (H5) results as markdown."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = path / f"{results['hypothesis']}_{results['taxonomy']}_{timestamp}.md"

    lines = [
        f"# {display_label(results['hypothesis'])} — {results['taxonomy']}",
        f"Run at: {results.get('run_at', timestamp)}",
        "",
    ]

    for model_result in results["results"]:
        reasoning = model_result.get("reasoning") or model_result.get("thinking", "none")
        repeats = model_result.get("repeats", 1)
        lines += [
            f"## {model_result['model_id']} | reasoning={reasoning} | {repeats}x repeats",
            "",
            "| Condition | Overall | Base-8 | Binomial SE | N | Perms |",
            "|-----------|:-------:|:------:|:-----------:|:-:|:-----:|",
        ]
        for condition, scores in model_result["conditions"].items():
            mean = scores.get("mean", scores["overall_accuracy"])
            bse = scores.get("binomial_se", 0.0)
            base8 = scores.get("base8_accuracy")
            b8 = f"{base8:.2%}" if base8 is not None else "—"
            perms = scores.get("n_permutations", "—")
            lines.append(f"| `{condition}` | {mean:.2%} | {b8} | {bse:.2%} | {scores['n']} | {perms} |")
        lines.append("")

        for condition, scores in model_result["conditions"].items():
            lines += [f"### {condition}", ""]

            concept_acc = scores.get("per_concept_accuracy") or scores.get("per_field_accuracy", {})
            label = "Per-concept accuracy (pooled over rotated copies)" if scores.get("per_concept_accuracy") else "Per-field accuracy"
            lines += [f"**{label}**", "", "| Field | Accuracy |", "|-------|:--------:|"]
            for name, acc in concept_acc.items():
                lines.append(f"| {name} | {acc:.2%} |")
            lines.append("")

        decomps = stats.h5_decompositions(model_result)
        if decomps:
            lines += ["", "## Condition summary", "",
                      "| Condition | Overall | Base-8 | Binomial SE |",
                      "|---|:-:|:-:|:-:|"]
            for cond, ov, b8, bse in _condition_rows(model_result["conditions"]):
                b8s = f"{b8:.2%}" if b8 is not None else "—"
                lines.append(f"| `{cond}` | {ov:.2%} | {b8s} | {bse:.2%} |")
            lines += _decomposition_md(decomps)

    with open(filename, "w") as f:
        f.write("\n".join(lines))
    print(f"  MD    -> {filename}")
    return filename


def print_results(results: dict):
    hyp = display_label(results["hypothesis"])
    tax = results["taxonomy"]
    print(f"\n{'='*65}")
    print(f"  Hypothesis: {hyp}  |  Taxonomy: {tax}")
    print(f"{'='*65}")
    for model_result in results["results"]:
        reasoning = model_result.get("reasoning") or model_result.get("thinking", "none")
        repeats = model_result.get("repeats", 1)
        print(f"\n  Model: {model_result['model_id']}  (reasoning={reasoning})  [{repeats}x]")
        for condition, scores in model_result["conditions"].items():
            mean = scores.get("mean", scores["accuracy"])
            se = scores.get("se", 0.0)
            bse = scores.get("binomial_se", 0.0)
            n = scores["n"]
            print(f"    {condition:<40}  acc={mean:.2%}  se={se:.2%}  binom={bse:.2%}  n={n}")


def save_json(results: dict, output_dir: str) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = path / f"{results['hypothesis']}_{results['taxonomy']}_{timestamp}.json"
    with open(filename, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  JSON  -> {filename}")
    return filename


def save_markdown(results: dict, output_dir: str) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = path / f"{results['hypothesis']}_{results['taxonomy']}_{timestamp}.md"

    lines = [
        f"# {display_label(results['hypothesis'])} — {results['taxonomy']}",
        f"Run at: {results.get('run_at', timestamp)}",
        "",
    ]

    for model_result in results["results"]:
        reasoning = model_result.get("reasoning") or model_result.get("thinking", "none")
        repeats = model_result.get("repeats", 1)
        lines += [
            f"## {model_result['model_id']} | reasoning={reasoning} | {repeats}x repeats",
            "",
            "| Condition | Accuracy | SE | Binomial SE | N |",
            "|-----------|:--------:|:--:|:-----------:|:-:|",
        ]
        for condition, scores in model_result["conditions"].items():
            mean = scores.get("mean", scores["accuracy"])
            se = scores.get("se", 0.0)
            bse = scores.get("binomial_se", 0.0)
            lines.append(f"| `{condition}` | {mean:.2%} | {se:.2%} | {bse:.2%} | {scores['n']} |")
        lines.append("")

        for condition, scores in model_result["conditions"].items():
            lines += [
                f"### {condition}",
                "",
                "| Category | Accuracy |",
                "|----------|:--------:|",
            ]
            for cat, cat_acc in scores["per_category_accuracy"].items():
                acc_str = f"{cat_acc:.2%}" if cat_acc is not None else "—"
                lines.append(f"| {cat} | {acc_str} |")
            lines.append("")

            lines += [
                "**Confusion matrix** (row = true, col = predicted)",
                "",
            ]
            categories = list(scores["confusion_matrix"].keys())
            lines.append("| | " + " | ".join(categories) + " |")
            lines.append("|---|" + "|".join(["---"] * len(categories)) + "|")
            for true_cat, row in scores["confusion_matrix"].items():
                counts = " | ".join(str(row[c]) for c in categories)
                lines.append(f"| **{true_cat}** | {counts} |")
            lines.append("")

    with open(filename, "w") as f:
        f.write("\n".join(lines))
    print(f"  MD    -> {filename}")
    return filename
