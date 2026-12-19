"""G + V: replay A on the six sample groups and check C's original inputs only."""

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import evaluate as b

from diagnosis.analyze_reference import key, read

A = "0b147a5a578080239be9364caf248f9f609f4d79"
C = "7dae5c0866ad60660552627bc3e81dd3f71b0970"
check = b.check
load = lambda path: json.loads(path.read_text(encoding="utf-8-sig"))


def fetch(root, revision, filename):
    target = root / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(
        subprocess.check_output(["git", "show", f"{revision}:improvement/{filename}"], cwd=b.ROOT)
    )
    return target


def verify_a(root, tables):
    script = fetch(root, A, "fuse.py")
    saved = fetch(root, A, "checks/sample_A/per_image.csv")
    receipt = load(fetch(root, A, "checks/sample_A/checks.json"))
    check(receipt["passed"] and receipt["lambda_value"] == 3, "sample A receipt")
    for f, h in receipt["input_sha256"].items():
        check(b.digest(b.ROOT / f.replace(chr(92), "/")) == h, f)
    oracle = tables["oracle"]
    groups = b.grouped(oracle)
    images = b.grouped(read(b.INPUTS["images"]))
    result = []
    for lam in b.LAMBDAS:
        out = root / f"a{lam}"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(script),
                "--components",
                str(b.INPUTS["components"]),
                "--zero-scores",
                str(b.INPUTS["images"]),
                "--lambda",
                str(lam),
                "--out",
                str(out),
            ],
            check=True,
        )
        actual = read(out / "per_image.csv")
        if lam == 3:
            published = read(saved)
            check(len(actual) == len(published), "A row count")
            errors = []
            for x, y in zip(actual, published):
                check(x.keys() == y.keys(), "A column mismatch")
                for field in x:
                    if field in b.KEY + b.IDS:
                        check(x[field] == y[field], field)
                    else:
                        delta = abs(float(x[field]) - float(y[field]))
                        check(delta <= 1e-12, (field, delta))
                        errors.append(delta)
            replay_error = max(errors)
            replay_differences = sum(e > 0 for e in errors)
            actual = published
        a = b.grouped(actual)
        check(set(a) == set(groups), "group coverage")
        worst = defaultdict(float)
        for k, expected in groups.items():
            b.aligned(a[k], expected, k)
            labels = [int(r["label"]) for r in expected]
            for r, t, src, z in zip(a[k], expected, images[k], images[k[0], 0, 10]):
                fields = {
                    f: t[f]
                    for f in ("visual_score", "textual_score", "pq_score", "map_max", "b", "d")
                }
                fields.update(
                    original_score=src["original_score"],
                    zero_original=z["original_score"],
                    w=t[f"w_{lam}"],
                    g_new=t["b"] + t[f"w_{lam}"] * (float(t["pq_score"]) - t["b"]),
                    reconstructed_original=t["original_formula"],
                    without_pq=t["no_pq"],
                    fixed_weight=1 / 6,
                    fixed_downweight=t["fixed"],
                    adaptive_score=t[f"adaptive_{lam}"],
                )
                check(float(r["lambda_value"]) == lam and 0 <= float(r["w"]) <= 1 / 3, k)
                for f, v in fields.items():
                    err = abs(b.score(r[f]) - b.score(v))
                    check(err <= b.SCORE_TOL, (k, f, err))
                    worst[f] = max(worst[f], err)
            for field, target in [
                ("original_score", "original"),
                ("reconstructed_original", "original"),
                ("without_pq", "no_pq"),
                ("fixed_downweight", "fixed"),
                ("adaptive_score", f"adaptive_{lam}"),
                ("zero_original", "zero"),
            ]:
                area = b.metrics(labels, [r[field] for r in a[k]])
                refkey = k if target != "zero" else (k[0], 0, 10)
                ref = next(
                    t for t in tables["per_group"] if key(t) == refkey and t["method"] == target
                )
                err = max(abs(x - ref[m + "_pct"]) for x, m in zip(area, b.METRICS[:2]))
                check(err <= b.METRIC_TOL, (k, field, err))
                worst["metrics_pp"] = max(worst["metrics_pp"], err)
        result.append(
            {
                "lambda_value": lam,
                "rows": len(actual),
                "max_metric_error_pp": worst.pop("metrics_pp"),
                "max_field_error_01": max(worst.values()),
                "max_weight_error_01": worst["w"],
            }
        )
    return {
        "commit": A,
        "script_sha256_lf": b.digest(script),
        "published_sample_3_reproduced": True,
        "replay_error_01": replay_error,
        "replay_differences": replay_differences,
        "published_csv_sha256_lf": b.digest(saved),
        "samples": result,
    }


def verify_c(root, scope, cats):
    files = {
        n: fetch(root, C, "data/" + scope + "/" + n)
        for n in (
            "checks.json",
            "component_scores.csv",
            "original_metrics.csv",
            "reference_positions.csv",
            "zero_scores.csv",
        )
    }
    receipt = load(files["checks.json"])
    check(
        receipt["scope"] == scope
        and receipt["passed"]
        and not receipt["heldout_classes_scored"]
        and not receipt["lambda_selected_or_tuned"],
        scope,
    )
    for f, record in receipt["outputs"].items():
        check(b.digest(files[f]) == record["sha256"], f)
    meta_path = (
        fetch(root, C, "data/validation/meta.json")
        if scope == "validation"
        else b.ROOT / "server_baselines/provenance/meta.json"
    )
    check(b.digest(meta_path) == receipt["meta"]["sha256"], "meta hash")
    meta = load(meta_path)
    rows = b.grouped(read(files["component_scores.csv"]) + read(files["zero_scores.csv"]))
    metrics = b.unique(read(files["original_metrics.csv"]))
    slots = b.grouped(read(files["reference_positions.csv"]))
    sources = b.unique(receipt["groups"])
    expected = {(c, s, t) for c in cats for s in (1, 2, 4) for t in (10, 20, 30)}
    check(set(slots) == expected, scope)
    expected.update((c, 0, 10) for c in cats)
    check(set(rows) == set(metrics) == set(sources) == expected, scope)
    history = b.unique(read(b.INPUTS["baseline"]))
    old = b.grouped(read(b.INPUTS["components"]))
    report = []
    for k in sorted(expected):
        c, s, t = k
        group = rows[k]
        m, source = metrics[k], sources[k]
        check(
            source["passed"]
            and source["pixel_mask_diff"] == 0
            and source["image_paths_labels_and_order"],
            k,
        )
        check(len(group) == int(m["query_count"]) == len(meta["test"][c]) == source["rows"], k)
        b.aligned(group, rows[c, 0, 10], k)
        refs = [v["reference_relative_path"] for v in slots.get(k, [])]
        check(len(refs) == s and refs == source["reference_paths_with_replacement"], k)
        check([int(v["position_1based"]) for v in slots.get(k, [])] == list(range(1, s + 1)), k)
        check(set(refs) <= {v["img_path"] for v in meta["train"][c] if v["anomaly"] == 0}, k)
        check(m["original_heatmap_sha256"] == source["prediction_files"]["pr_masks"]["sha256"], k)
        if scope == "development":
            check(json.loads(history[k]["references"]) == refs, k)
            check(
                all(
                    abs(float(history[k][f + "_pct"]) - float(m[f + "_pct"])) < b.METRIC_TOL
                    for f in b.METRICS
                ),
                k,
            )
        for f in b.METRICS:
            check(abs(float(m[f + "_pct"]) - source["metrics_pct"][f]) < b.METRIC_TOL, (k, f))
        y, values = [], []
        worst = 0.0
        for i, (r, img) in enumerate(zip(group, meta["test"][c])):
            check(
                int(r["query_index_0based"]) == i
                and r["query_relative_path"] == img["img_path"]
                and int(r["label"]) == img["anomaly"],
                (k, i),
            )
            y.append(int(r["label"]))
            peak = b.score(r["map_max"])
            if s:
                fields = ("visual_score", "textual_score", "pq_score")
                if k in old:
                    check(
                        all(
                            float(r[f]) == float(old[k][i][f])
                            for f in fields + ("map_max", "final_score")
                        ),
                        k,
                    )
                original = b.score(r["baseline_final_score"])
                check(original == b.score(r["final_score"]), k)
                err = abs(b.harmonic(sum(b.score(r[f]) for f in fields) / 3, peak) - original)
                check(err <= b.SCORE_TOL, (k, i, err))
                worst = max(worst, err)
            else:
                original = b.score(r["original_score"])
            values.append(original)
        check(sum(y) == int(m["anomalous_count"]) and y.count(0) == int(m["normal_count"]), k)
        err = max(
            abs(v - float(m[f + "_pct"])) for v, f in zip(b.metrics(y, values), b.METRICS[:2])
        )
        check(err <= b.METRIC_TOL, (k, err))
        report.append(
            {
                "category": c,
                "shot": s,
                "seed": t,
                "n": len(y),
                "repeated_slots": s - len(set(refs)),
                "metric_error_pp": err,
                "reconstruction_error_01": worst if s else None,
            }
        )
    return {
        "groups": len(rows),
        "zero_rows": sum(r["n"] for r in report if not r["shot"]),
        "component_rows": sum(r["n"] for r in report if r["shot"]),
        "max_error_pp": max(r["metric_error_pp"] for r in report),
        "max_error_01": max(r["reconstruction_error_01"] or 0 for r in report),
        "hashes": {n: b.digest(p) for n, p in files.items()},
        "detail": report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        result = {
            "A": verify_a(root, b.sample()[1]),
            "C_commit": C,
            "development": verify_c(root, "development", ["screw", "bottle", "grid"]),
            "validation": verify_c(root, "validation", ["carpet", "capsule"]),
            "B_code_sha256_lf": b.digest(Path(__file__)),
            "B_evaluator_sha256_lf": b.digest(Path(b.__file__)),
            "base": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=b.ROOT, text=True
            ).strip(),
            "passed": True,
            "selected_lambda": None,
        }
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("G + V: PASS", args.out)
