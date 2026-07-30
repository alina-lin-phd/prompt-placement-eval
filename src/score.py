from collections import defaultdict
from math import sqrt
from statistics import fmean, stdev


def accuracy(predictions: list[str], ground_truth: list[str]) -> float:
    if not predictions:
        return 0.0
    return sum(p == g for p, g in zip(predictions, ground_truth)) / len(predictions)


def aggregate_repeats(repeat_results: list[dict], primary_key: str) -> dict:
    """Combine N per-condition score dicts into one, adding mean/SE on the primary metric.

    repeat_results: list (length N) of {condition: score_dict}, one per repeat.
    primary_key: "accuracy" (single-field) or "overall_accuracy" (multi-field).

    Keeps the last repeat's full detail (confusion matrix, per-field, etc.) and adds
    mean, se (standard error of the mean across repeats), and the per-repeat values.
    With a single repeat, se is 0.0 (no across-run variance is observable).
    """
    conditions = list(repeat_results[0].keys())
    aggregated: dict = {}
    for cond in conditions:
        values = [rr[cond][primary_key] for rr in repeat_results]
        mean = fmean(values)
        se = stdev(values) / sqrt(len(values)) if len(values) > 1 else 0.0
        n = repeat_results[-1][cond].get("n", 0)
        # binomial SE of a proportion: sampling uncertainty from finite n, independent of
        # run-to-run variance. With temperature=0 the across-repeat se collapses to ~0, so
        # this is the meaningful uncertainty on a single deterministic run.
        binomial_se = sqrt(mean * (1 - mean) / n) if n > 0 else 0.0
        detail = dict(repeat_results[-1][cond])
        detail["mean"] = mean
        detail["se"] = se
        detail["binomial_se"] = binomial_se
        detail["repeat_values"] = values
        detail["repeats"] = len(values)
        detail["primary_key"] = primary_key
        aggregated[cond] = detail
    return aggregated


def per_category_accuracy(predictions: list[str], ground_truth: list[str], categories: list[str]) -> dict[str, float | None]:
    counts: dict[str, dict] = {cat: {"correct": 0, "total": 0} for cat in categories}
    for pred, gt in zip(predictions, ground_truth):
        if gt in counts:
            counts[gt]["total"] += 1
            if pred == gt:
                counts[gt]["correct"] += 1
    return {
        cat: (v["correct"] / v["total"] if v["total"] > 0 else None)
        for cat, v in counts.items()
    }


def confusion_matrix(predictions: list[str], ground_truth: list[str], categories: list[str]) -> dict[str, dict[str, int]]:
    matrix = {gt: {pred: 0 for pred in categories} for gt in categories}
    for pred, gt in zip(predictions, ground_truth):
        if gt in matrix and pred in matrix[gt]:
            matrix[gt][pred] += 1
    return matrix


def score_condition(predictions: list[str], ground_truth: list[str], categories: list[str]) -> dict:
    return {
        "accuracy": accuracy(predictions, ground_truth),
        "n": len(predictions),
        "per_category_accuracy": per_category_accuracy(predictions, ground_truth, categories),
        "confusion_matrix": confusion_matrix(predictions, ground_truth, categories),
        "predictions": predictions,
        "ground_truth": ground_truth,
    }


# --- multi-field scoring ---

def score_multi_field_condition(
    predictions: list[dict[str, str]],
    ground_truth: list[dict[str, str]],
    fields: dict[str, dict],
) -> dict:
    """
    Score a multi-field classification condition.

    Per-field accuracy: accuracy on each individual field.
    Overall accuracy: mean of the per-field accuracies.
    """
    field_names = list(fields.keys())
    n = len(predictions)

    per_field: dict[str, float] = {}
    for field in field_names:
        preds = [p.get(field, "") for p in predictions]
        gts = [g.get(field, "") for g in ground_truth]
        per_field[field] = accuracy(preds, gts)

    overall = sum(per_field.values()) / len(per_field) if per_field else 0.0

    return {
        "overall_accuracy": overall,
        "n": n,
        "per_field_accuracy": per_field,
        "predictions": predictions,
        "ground_truth": ground_truth,
    }


def score_load_cell(
    perm_results: list[dict],
    ground_truth: dict[str, list[str]],
    base_fields: list[str],
    concept_of: dict[str, str],
    load: int,
    block_size: int,
) -> dict:
    """Score one (condition, load) cell of the load+permutation sweep.

    perm_results: one entry per field-order permutation, each {"order": [field,...],
                  "preds": [ {field: label} per query ]}.
    ground_truth: field -> list of gold labels (one per query).
    base_fields:  the 8 original concepts, scored as the across-load anchor set.
    concept_of:   field -> base concept (for pooling a concept across its rotated clones).

    Reports overall accuracy (all presented fields), base-8 accuracy (anchor), per-field,
    per-concept (pooled across rotated copies), and a position profile (accuracy by field
    slot, pooled over permutations so concept identity is decorrelated from position). Also
    keeps per-query base-8 correctness for clustered bootstrapping.
    """
    base_set = set(base_fields)
    nq = len(next(iter(ground_truth.values())))

    field_ct: dict[str, list[int]] = defaultdict(lambda: [0, 0])     # field -> [correct, total]
    concept_ct: dict[str, list[int]] = defaultdict(lambda: [0, 0])   # concept -> [correct, total]
    slot_ct: dict[int, list[int]] = defaultdict(lambda: [0, 0])      # within-block slot -> [c, t]
    band_ct: dict[int, list[int]] = defaultdict(lambda: [0, 0])      # block band (0=early) -> [c, t]
    per_query_base = [[] for _ in range(nq)]                          # query -> [bool,...] over base-field decisions
    per_query_all = [[] for _ in range(nq)]                           # query -> [bool,...] over ALL presented fields
    overall_c = overall_t = base_c = base_t = 0

    for pr in perm_results:
        order, preds = pr["order"], pr["preds"]
        for qi in range(nq):
            pred = preds[qi]
            for gpos, field in enumerate(order):  # 0-based global position
                ok = int(pred.get(field) == ground_truth[field][qi])
                field_ct[field][0] += ok; field_ct[field][1] += 1
                concept_ct[concept_of[field]][0] += ok; concept_ct[concept_of[field]][1] += 1
                # within-block slot (1-based) and block band (0=early third of the prompt). Because
                # blocks are shifted orderings, a slot pools different concepts across blocks, so
                # both profiles are concept-marginalized -> they isolate position, not difficulty.
                slot = gpos % block_size + 1
                band = gpos // block_size
                slot_ct[slot][0] += ok; slot_ct[slot][1] += 1
                band_ct[band][0] += ok; band_ct[band][1] += 1
                overall_c += ok; overall_t += 1
                per_query_all[qi].append(bool(ok))
                if field in base_set:
                    base_c += ok; base_t += 1
                    per_query_base[qi].append(bool(ok))

    overall = overall_c / overall_t if overall_t else 0.0
    base8 = base_c / base_t if base_t else 0.0
    return {
        "overall_accuracy": overall,
        "base8_accuracy": base8,
        "n": nq,
        "load": load,
        "n_permutations": len(perm_results),
        "per_field_accuracy": {f: c / t for f, (c, t) in field_ct.items()},
        "per_concept_accuracy": {c: cc / tt for c, (cc, tt) in concept_ct.items()},
        "position_accuracy": {slot: c / t for slot, (c, t) in sorted(slot_ct.items())},
        "band_accuracy": {band: c / t for band, (c, t) in sorted(band_ct.items())},
        "per_query_base_correct": per_query_base,
        "per_query_all_correct": per_query_all,
    }
