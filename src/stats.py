"""Statistics for the H5 independent-field condition matrix.

The matrix compares conditions at a single load (e.g. @24), and conditions are PAIRED at the
query level: every condition labels the same queries under the same field orders. So the right
statistic is a paired CONTRAST between two conditions, with uncertainty from a bootstrap that
resamples whole QUERIES (clustered) -- the per-field decisions within a query are correlated, so
resampling queries keeps that dependency intact.

Contrasts run on two metrics:
  base8 -- the 8 base concepts (confusable-clone-controlled anchor; identical across loads).
  all   -- every presented field.

The contrasts are organized into three decompositions (see H5_DECOMPOSITIONS):
  placement ladder, structural grounding (schema present vs free-form), reasoning grounding (CoT).

(The earlier load-interaction / position-slope statistics tested the dilution hypothesis, which
is falsified; they have been removed.)
"""
import random


def _ci(vals: list[float]) -> tuple[float, float]:
    s = sorted(vals)
    return s[int(0.025 * len(s))], s[int(0.975 * len(s))]


def _get_cell(conditions: dict, cond: str, load: int | None) -> dict | None:
    """Resolve a condition's score cell. Cells are keyed either bare (`cond`, single-load runs)
    or `cond@load` (multi-load sweeps)."""
    if cond in conditions:
        return conditions[cond]
    if load is not None and f"{cond}@{load}" in conditions:
        return conditions[f"{cond}@{load}"]
    matches = [k for k in conditions if k.split("@")[0] == cond]
    return conditions[matches[0]] if len(matches) == 1 else None


def condition_contrast(model_result: dict, cond_a: str, cond_b: str, metric: str = "base8",
                       load: int | None = None, B: int = 10000, seed: int = 0) -> dict | None:
    """Paired contrast cond_a - cond_b on `metric` ('base8' or 'all'), bootstrap clustered by
    query. Returns None if either cell or its per-query record is missing."""
    conds = model_result["conditions"]
    key = "per_query_base_correct" if metric == "base8" else "per_query_all_correct"
    a, b = _get_cell(conds, cond_a, load), _get_cell(conds, cond_b, load)
    if not a or not b or key not in a or key not in b:
        return None
    A, Bm = a[key], b[key]
    n = len(A)

    def acc(vecs: list[list[bool]], idx: list[int]) -> float:
        c = sum(sum(vecs[i]) for i in idx)
        t = sum(len(vecs[i]) for i in idx)
        return c / t if t else 0.0

    full = list(range(n))
    acc_a, acc_b = acc(A, full), acc(Bm, full)
    point = acc_a - acc_b

    rng = random.Random(seed)
    boot = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        boot.append(acc(A, idx) - acc(Bm, idx))
    p = 2 * min(sum(d <= 0 for d in boot), sum(d >= 0 for d in boot)) / B

    return {
        "cond_a": cond_a, "cond_b": cond_b, "metric": metric,
        "acc_a": acc_a, "acc_b": acc_b, "gap": point, "ci": _ci(boot),
        "p": min(p, 1.0), "n_queries": n, "B": B,
    }


# Each decomposition is (title, [(cond_a, cond_b, what the gap means), ...]).
H5_DECOMPOSITIONS = [
    ("Placement ladder (def in system / schema / user)", [
        ("def_system", "def_schema", "system − schema"),
        ("def_schema", "def_user", "schema − user"),
        ("def_system", "def_user", "system − user (span)"),
    ]),
    ("Structural grounding (schema present vs free-form)", [
        ("def_system", "def_system_freeform", "anchor value @system"),
        ("def_user", "def_user_freeform", "anchor value @user"),
        ("def_schema", "def_system", "carrier on top of anchor"),
    ]),
    ("Reasoning grounding (CoT)", [
        ("def_system_global_cot", "def_system", "global CoT lift"),
        ("def_system_perfield_cot", "def_system_global_cot", "locality lift (per-field − global)"),
        ("def_system_perfield_cot", "def_system", "per-field total lift"),
    ]),
]


def h5_decompositions(model_result: dict, metrics: tuple[str, ...] = ("base8", "all"),
                      load: int | None = None, B: int = 10000, seed: int = 0) -> list[dict]:
    """Run every contrast in H5_DECOMPOSITIONS on each metric. Contrasts whose conditions are
    absent from the run are skipped. Returns [] if no contrast is computable."""
    out = []
    for title, contrasts in H5_DECOMPOSITIONS:
        rows = []
        for a, b, note in contrasts:
            by_metric = {}
            for m in metrics:
                r = condition_contrast(model_result, a, b, metric=m, load=load, B=B, seed=seed)
                if r:
                    by_metric[m] = r
            if by_metric:
                rows.append({"cond_a": a, "cond_b": b, "note": note, "by_metric": by_metric})
        if rows:
            out.append({"title": title, "rows": rows})
    return out


def _fmt_metric(r: dict | None) -> str:
    if not r:
        return "       —            "
    lo, hi = r["ci"]
    return f"{r['gap']:+.1%} [{lo:+.1%},{hi:+.1%}] p={r['p']:.2f}"


def format_decompositions(decomps: list[dict], metrics: tuple[str, ...] = ("base8", "all")) -> list[str]:
    """Terminal lines: one block per decomposition, one row per contrast, both metrics side by side."""
    lines = []
    n = decomps[0]["rows"][0]["by_metric"]
    sample = next(iter(n.values()))
    note_w = 36
    lines.append(f"H5 contrasts, bootstrap clustered by query (B={sample['B']}, n={sample['n_queries']}):")
    head = " " * (4 + note_w) + "  ".join(f"{m:^24}" for m in metrics)
    lines.append(head)
    for d in decomps:
        lines.append(f"  {d['title']}")
        for row in d["rows"]:
            cells = "  ".join(f"{_fmt_metric(row['by_metric'].get(m)):24}" for m in metrics)
            lines.append(f"    {row['note']:<{note_w}}{cells}")
    return lines
