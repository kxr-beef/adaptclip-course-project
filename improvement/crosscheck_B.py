"""Optional independent sample cross-check. Requires scikit-learn."""

import argparse
import csv
import json
import math
from pathlib import Path

import sklearn
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

DATA = Path(__file__).resolve().parents[1] / "diagnosis/data"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["category"], int(r["shot"]), int(r["seed"])


def predict(row, method):
    if method in ("original", "zero"):
        return float(row["original_score"])
    v, t, p, m = [
        float(row[col]) for col in ("visual_score", "textual_score", "pq_score", "map_max")
    ]
    b = (v + t) / 2
    if method == "fixed":
        w = 1 / 6
    elif method == "no_pq":
        w = 0
    else:
        w = math.exp(-int(method.split("_")[1]) * abs(p - b)) / 3
    g = (1 - w) * b + w * p
    return 2 / (1 / g + 1 / m) if g and m else 0.0


def run(folder):
    images = read(DATA / "image_scores.csv")
    components = read(DATA / "component_scores.csv")
    table = read(folder / "per_group.csv")
    expected = {
        (c, shot, 10, method)
        for c in ("screw", "grid", "bottle")
        for shot in (2, 4)
        for method in [
            "original",
            "fixed",
            "no_pq",
            "adaptive_0",
            "adaptive_1",
            "adaptive_3",
            "adaptive_5",
            "adaptive_10",
        ]
    }
    expected.update((c, 0, 10, "zero") for c in ("screw", "grid", "bottle"))
    if len(table) != len(expected) or {(*key(r), r["method"]) for r in table} != expected:
        raise ValueError("Unexpected methods/groups")
    errors = []
    for r in table:
        method = r["method"]
        source = images if method in ("zero", "original") else components
        group = [t for t in source if key(t) == key(r)]
        y = [int(t["label"]) for t in group]
        scores = [predict(t, method) for t in group]
        p, rec, _ = precision_recall_curve(y, scores)
        for field, value in [
            ("I-AUROC_pct", roc_auc_score(y, scores)),
            ("I-AUPR_pct", auc(rec, p)),
        ]:
            err = abs(100 * value - float(r[field]))
            if not err <= 1e-9:
                raise ValueError((key(r), method, field, err))
            errors.append(err)
    return {
        "sklearn": sklearn.__version__,
        "rows": len(table),
        "metric_checks": len(errors),
        "max_abs_error_pp": float(max(errors)),
        "passed": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder), indent=2))
