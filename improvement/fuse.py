"""Score saved AdaptCLIP components without running the backbone."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

TOLERANCE = 2e-6
FIXED_WEIGHT = 1 / 6
SCORE_FIELDS = ("visual_score", "textual_score", "pq_score", "map_max", "final_score")


def harmonic(a, b):
    return 2 * a * b / (a + b) if a + b else 0.0


def fuse(v, t, p, m, lambda_value):
    """Return the evidence, weights and all image-level control scores."""
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (v, t, p, m)):
        raise ValueError("Component scores must be finite and between 0 and 1")
    if not math.isfinite(lambda_value) or lambda_value < 0:
        raise ValueError("lambda must be finite and nonnegative")
    b = (v + t) / 2
    d = abs(p - b)
    w = math.exp(-lambda_value * d) / 3
    g_new = (1 - w) * b + w * p
    return {
        "b": b, "d": d, "w": w, "g_new": g_new,
        "reconstructed_original": harmonic((v + t + p) / 3, m),
        "without_pq": harmonic(b, m),
        "fixed_weight": FIXED_WEIGHT,
        "fixed_downweight": harmonic((1 - FIXED_WEIGHT) * b + FIXED_WEIGHT * p, m),
        "adaptive_score": harmonic(g_new, m),
    }


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def identity(row):
    return (row["category"], int(row["shot"]), int(row["seed"]), row["query_id"])


def prepare(components, zero_scores, lambda_value):
    zero = {}
    for row in zero_scores:
        if int(row["shot"]) != 0:
            continue
        key = (row["category"], row["query_id"])
        score = float(row["original_score"])
        if key in zero or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid or duplicate zero-shot row: {key}")
        zero[key] = row
    seen = set()
    groups = {}
    results = []
    max_error = max_zero_lambda_error = 0.0
    for row in components:
        key = identity(row)
        category, shot, seed, query_id = key
        if key in seen or shot not in (1, 2, 4):
            raise ValueError(f"Invalid or duplicate sample: {key}")
        seen.add(key)
        reference = zero[(category, query_id)]
        label = int(row["label"])
        if label not in (0, 1) or any(row[k] != reference[k] for k in ("label", "query_relative_path")):
            raise ValueError(f"Label/path mismatch: {key}")
        v, t, p, m, original = (float(row[k]) for k in SCORE_FIELDS)
        if not math.isfinite(original) or not 0 <= original <= 1:
            raise ValueError(f"Invalid original score: {key}")
        if row.get("baseline_final_score") and float(row["baseline_final_score"]) != original:
            raise ValueError(f"Saved original mismatch: {key}")
        values = fuse(v, t, p, m, lambda_value)
        error = abs(values["reconstructed_original"] - original)
        zero_error = abs(fuse(v, t, p, m, 0)["adaptive_score"] - original)
        if max(error, zero_error) > TOLERANCE:
            raise ValueError(f"Original reconstruction mismatch: {key}")
        max_error = max(max_error, error)
        max_zero_lambda_error = max(max_zero_lambda_error, zero_error)
        groups.setdefault(key[:3], set()).add(query_id)
        results.append(dict(category=category, shot=shot, seed=seed, query_id=query_id,
                            query_relative_path=row["query_relative_path"], label=label,
                            visual_score=v, textual_score=t, pq_score=p, map_max=m,
                            original_score=original, zero_original=float(reference["original_score"]),
                            lambda_value=lambda_value, **values))
    if not results:
        raise ValueError("No few-shot component rows")
    expected = {}
    for category, query_id in zero:
        expected.setdefault(category, set()).add(query_id)
    for group, ids in groups.items():
        if ids != expected[group[0]]:
            raise ValueError(f"Incomplete or mismatched test IDs: {group}")
    return results, {
        "passed": True, "groups": len(groups), "rows": len(results),
        "group_counts": [{"category": c, "shot": k, "seed": s, "n": len(ids)}
                         for (c, k, s), ids in sorted(groups.items())],
        "lambda_value": lambda_value, "fixed_weight": FIXED_WEIGHT,
        "max_original_reconstruction_error": max_error,
        "max_lambda_zero_reconstruction_error": max_zero_lambda_error,
        "tolerance": TOLERANCE,
        "min_weight": min(r["w"] for r in results),
        "max_weight": max(r["w"] for r in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", type=Path, required=True)
    parser.add_argument("--zero-scores", type=Path, required=True)
    parser.add_argument("--lambda", dest="lambda_value", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    rows, checks = prepare(read_rows(args.components), read_rows(args.zero_scores), args.lambda_value)
    checks["input_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (args.components, args.zero_scores)}
    checks["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.out.mkdir(parents=True)
    with (args.out / "per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: {checks['groups']} groups, {checks['rows']} rows; max error {checks['max_lambda_zero_reconstruction_error']:.3g}")


if __name__ == "__main__":
    main()
