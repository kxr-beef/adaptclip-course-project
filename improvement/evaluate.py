"""B1 independent evaluator, Python 3.9+. No model inference or parameter selection."""

import argparse
import csv
import hashlib
import json
import math
import statistics as stats
import subprocess
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diagnosis import analyze_reference as prior

DATA = ROOT / "diagnosis/data"
INPUTS = {
    "components": DATA / "component_scores.csv",
    "replay": DATA / "component_checks.json",
    "images": DATA / "image_scores.csv",
    "manifest": DATA / "manifest.json",
    "checks": DATA / "checks.json",
    "baseline": ROOT / "server_baselines/run/per_group.csv",
    "previous_pairs": ROOT / "diagnosis/results/B_full/pair_changes.csv",
}
SAMPLE = set(product(("screw", "bottle", "grid"), (2, 4), (10,)))
LAMBDAS = (0, 1, 3, 5, 10)
SCORE_TOL = 2e-6
METRIC_TOL = 1e-6  # percentage points
METRICS = ("I-AUROC", "I-AUPR", "P-AUROC", "P-AUPR")
KEY = ("category", "shot", "seed")
IDS = ("query_id", "query_relative_path", "label")


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def digest(path):
    # The exported CSV files are LF in git. Normalize Windows checkouts.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def score(x):
    v = float(x)
    check(0 <= v <= 1, f"invalid score: {x}")
    return v


def harmonic(x, y):
    return 0.0 if x + y == 0 else 2 * x * y / (x + y)


def fuse(v, t, p, m):
    """Reference oracle only. Equivalent affine form independent of A's code."""
    v, t, p, m = map(score, (v, t, p, m))
    b = (v + t) / 2
    d = abs(p - b)
    result = {
        "b": b,
        "d": d,
        "original_formula": harmonic((v + t + p) / 3, m),
        "no_pq": harmonic(b, m),
        "fixed": harmonic(b + (p - b) / 6, m),
    }
    for lam in LAMBDAS:
        w = math.exp(-lam * d) / 3
        check(0 <= w <= 1 / 3, "invalid weight")
        result[f"w_{lam}"] = w
        result[f"adaptive_{lam}"] = harmonic(b + w * (p - b), m)
    return result


def metrics(y, s):
    """Explicit threshold scan. Return ROC and trapezoid PR areas in percent."""
    check(len(y) == len(s) and set(y) == {0, 1}, "need aligned scores and both labels")
    scores = list(map(score, s))
    pos, neg = sum(y), len(y) - sum(y)
    tp = fp = 0
    precision = 1.0
    roc = pr = 0.0
    for cut in sorted(set(scores), reverse=True):
        new_tp = sum(label for label, x in zip(y, scores) if x >= cut)
        new_fp = sum(x >= cut for x in scores) - new_tp
        new_precision = new_tp / (new_tp + new_fp)
        roc += (new_fp - fp) * (tp + new_tp) / 2
        pr += (new_tp - tp) * (precision + new_precision) / 2
        tp, fp, precision = new_tp, new_fp, new_precision
    result = (100 * roc / (pos * neg), 100 * pr / pos)
    check(
        max(abs(a - b) for a, b in zip(result, prior.metrics(y, scores))) < 1e-9,
        "threshold scan vs grouped implementation",
    )
    return result


def unique(rows):
    result = {}
    for r in rows:
        k = prior.key(r)
        check(k not in result, ("duplicate group", k))
        result[k] = r
    return result


def grouped(rows):
    result = defaultdict(list)
    for r in rows:
        result[prior.key(r)].append(r)
    return result


def aligned(rows, reference, k):
    def identifiers(table):
        return [tuple(r[f] for f in IDS) for r in table]

    for f in IDS[:2]:
        check(len({r[f] for r in rows if r[f].strip()}) == len(rows), (k, f))
    check(identifiers(rows) == identifiers(reference), (k, "ID / path / label / order"))


def receipt(k):
    category, shot, seed = k
    return INPUTS["baseline"].parent / "groups" / f"{category}_{shot}shot_seed{seed}.json"


def read_inputs():
    def load(name):
        return json.loads(INPUTS[name].read_text(encoding="utf-8-sig"))

    replay, manifest, audit = map(load, ("replay", "manifest", "checks"))
    check(replay["passed"] and audit["passed"], "C export checks failed")
    check(digest(INPUTS["components"]) == replay["final_table"]["sha256"], "component hash")
    check(
        digest(INPUTS["images"]) == manifest["tables"]["image_scores.csv"]["sha256"], "image hash"
    )
    comps, images = (grouped(prior.read(INPUTS[k])) for k in ("components", "images"))
    base, old = (unique(prior.read(INPUTS[k])) for k in ("baseline", "previous_pairs"))
    evidence = unique(replay["groups"])
    sources = unique(audit["baseline_groups"])
    slots = unique(manifest["ordered_reference_groups"])
    check(
        set(comps) == set(evidence) == SAMPLE and sum(map(len, comps.values())) == 642,
        "sample coverage",
    )
    for k, rows in comps.items():
        record = evidence[k]
        aligned(rows, images[k], k)
        aligned(rows, images[k[0], 0, 10], k)
        check(
            record["passed"] and record["heatmaps_bitwise_equal"] and record["rows"] == len(rows), k
        )
        refs = json.loads(base[k]["references"])
        check(
            len(refs) == k[1]
            and refs
            == record["reference_relative_paths"]
            == sources[k]["reference_relative_paths"]
            == slots[k]["baseline_reference_paths"],
            (k, "ordered references"),
        )
        for f in ("pr_masks", "pr_anomalys", "gt_anomalys", "query_paths"):
            check(
                record["baseline_files"][f]["sha256"] == sources[k]["inputs"][f]["sha256"], (k, f)
            )
        for r, ref in zip(rows, images[k]):
            check(
                score(r["final_score"])
                == score(r["baseline_final_score"])
                == score(ref["original_score"])
                and score(r["map_max"]) == score(ref["map_max"]),
                (k, r["query_id"]),
            )
    return comps, images, base, sources, old


def loss_row(category, shot, method, metric, delta):
    losses = [-v for v in delta if v < 0]
    return {
        "category": category,
        "shot": shot,
        "method": method,
        "n_groups": len(delta),
        "metric": metric,
        "below_zero": len(losses),
        "above_zero": sum(v > 0 for v in delta),
        "tied_zero": delta.count(0),
        "mean_loss_pp": stats.mean(losses) if losses else None,
        "worst_loss_pp": max(losses, default=None),
    }


def aggregate(rows):
    """Group by category, shot and method. Never pool repeated zero-shot controls."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["category"], r["shot"], r["method"]].append(r)
    summary, degradation = [], []
    for (c, shot, method), items in sorted(groups.items()):
        check(len({r["seed"] for r in items}) == len(items), "duplicate seed")
        info = {"category": c, "shot": shot, "method": method, "n_seeds": len(items)}
        result = info.copy()
        for field in items[0]:
            if field.endswith(("_pct", "_pp")):
                x = [r[field] for r in items]
                result[field + "_mean"] = stats.mean(x)
                result[field + "_sd_pp"] = stats.stdev(x) if len(x) > 1 else None
        summary.append(result)
        if shot:
            for metric in METRICS[:2]:
                delta = [r[metric + "_vs_zero_pp"] for r in items]
                degradation.append(loss_row(c, shot, method, metric, delta))
    # Count the number of groups below zero-shot across the full supplied scope.
    for method in sorted({r["method"] for r in rows if r["shot"]}):
        subset = [r for r in rows if r["method"] == method and r["shot"]]
        for metric in METRICS[:2]:
            delta = [r[metric + "_vs_zero_pp"] for r in subset]
            degradation.append(loss_row("ALL", "ALL", method, metric, delta))
    return summary, degradation


def compare(y, reference, current, expected):
    changes, _ = prior.pairs(y, reference, current)
    check(abs(changes["delta_pp"] - expected) < METRIC_TOL, "AUROC vs pair count")
    changes["identity_error_pp"] = changes["delta_pp"] - expected
    return changes


def sample():
    comps, images, base, sources, history = read_inputs()
    rows, changes, oracle, checks = [], [], [], []
    keys = SAMPLE | {(k[0], 0, 10) for k in SAMPLE}
    saved = {}
    for k in sorted(keys):
        y = [int(r["label"]) for r in images[k]]
        x = [score(r["original_score"]) for r in images[k]]
        ref = base[k]
        published = json.loads(receipt(k).read_text(encoding="utf-8-sig"))
        check(prior.key(published) == k, ("group receipt", k))
        for metric in METRICS:
            check(
                abs(100 * score(published["unified"][metric]) - float(ref[metric + "_pct"])) < 1e-9,
                (k, metric, "unified CSV/JSON disagreement"),
            )
        check(
            len(y) == int(ref["query_count"])
            and sum(y) == int(ref["anomalous_count"])
            and y.count(0) == int(ref["normal_count"]),
            (k, "counts"),
        )
        raw = metrics(y, x)
        check(all(0 <= float(ref[m + "_pct"]) <= 100 for m in METRICS), (k, "published values"))
        error = max(abs(v - float(ref[m + "_pct"])) for m, v in zip(METRICS, raw))
        check(error <= METRIC_TOL, (k, "published metrics", error))
        saved[k] = (x, raw)
        trace = dict(
            **prior.identity(k),
            n=len(y),
            normal=y.count(0),
            abnormal=sum(y),
            references=json.loads(ref["references"]),
            I_AUROC_pct=raw[0],
            I_AUPR_pct=raw[1],
            max_published_error_pp=error,
            heatmap_sha256=sources[k]["inputs"]["pr_masks"]["sha256"],
        )
        checks.append(trace)
        methods = {"zero" if not k[1] else "original": x}
        if k[1]:
            zs, zm = saved[k[0], 0, 10]
            generated = []
            for r in comps[k]:
                fields = ("visual_score", "textual_score", "pq_score", "map_max")
                vals = fuse(*(r[f] for f in fields))
                generated.append(vals)
                oracle.append({**{f: r[f] for f in KEY + IDS + fields}, **vals})
            for name in ("original_formula", "adaptive_0"):
                predictions = [r[name] for r in generated]
                err = max(abs(a - b) for a, b in zip(predictions, x))
                trace[name + "_max_abs_error"] = err
                check(err <= SCORE_TOL, (k, name, err))
                area_error = max(abs(a - b) for a, b in zip(metrics(y, predictions), raw))
                trace[name + "_max_metric_error_pp"] = area_error
                check(area_error <= METRIC_TOL, (k, name, "ranking changed", area_error))
            for name in ("no_pq", "fixed", *(f"adaptive_{v}" for v in LAMBDAS)):
                methods[name] = [r[name] for r in generated]
        for name, s in methods.items():
            fields = dict(**prior.identity(k), method=name)
            roc, pr = metrics(y, s)
            row = dict(**fields, n=len(y), heatmap_sha256=trace["heatmap_sha256"])
            for m, v in zip(
                METRICS, (roc, pr, float(ref["P-AUROC_pct"]), float(ref["P-AUPR_pct"]))
            ):
                check(0 <= v <= 100, m)
                row[m + "_pct"] = v
            if k[1]:
                for j, m in enumerate(METRICS[:2]):
                    row[m + "_vs_zero_pp"] = (roc, pr)[j] - zm[j]
                    row[m + "_vs_original_pp"] = (roc, pr)[j] - raw[j]
                for target, scores, values in [("zero", zs, zm), ("original", x, raw)]:
                    stats_row = compare(y, scores, s, roc - values[0])
                    if name == "original" and target == "zero":
                        check(
                            all(
                                stats_row[f] == int(history[k][f])
                                for f in (
                                    "pairs",
                                    "improved",
                                    "degraded",
                                    "unchanged",
                                    "half_up",
                                    "half_down",
                                )
                            ),
                            k,
                        )
                    changes.append(dict(**fields, vs=target, **stats_row))
            rows.append(row)
    summary, losses = aggregate(rows)
    return checks, {
        "per_group": rows,
        "summary": summary,
        "degradation": losses,
        "pair_changes": changes,
        "oracle": oracle,
    }


def verify_a(path, oracle):
    """Optional B1 agreement test: compare all fields and re-evaluate A's vectors."""
    a = grouped(prior.read(path))
    expected = grouped(oracle)
    check(set(a) == set(expected), "A group coverage")
    numerical = list(oracle[0])[len(KEY + IDS) :]
    worst = {col: 0.0 for col in numerical}
    worst_area = 0.0
    for k, rows in expected.items():
        aligned(a[k], rows, k)
        y = [int(r["label"]) for r in rows]
        for col in numerical:
            local = [score(r[col]) for r in rows]
            other = [score(r[col]) for r in a[k]]
            if col.startswith("w_"):
                check(max(other) <= 1 / 3 + 1e-7, (k, col))
            err = max(abs(l - r) for l, r in zip(local, other))
            check(err <= SCORE_TOL, (k, col, err))
            worst[col] = max(worst[col], err)
            if col in ("no_pq", "fixed", "original_formula") or col.startswith("adaptive_"):
                delta = max(abs(l - r) for l, r in zip(metrics(y, local), metrics(y, other)))
                check(delta <= METRIC_TOL, (k, col, "metric difference pp", delta))
                worst_area = max(worst_area, delta)
    return {
        "status": "passed",
        "sha256": digest(path),
        "max_abs_by_column": worst,
        "max_metric_error_pp": worst_area,
    }


def write_table(path, rows):
    # Zero-shot has no paired deltas; keep those cells blank.
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument(
        "--a-scores", type=Path, help="Optional independent A wide CSV, see B_evaluation.md"
    )
    args = p.parse_args()
    checks, tables = sample()
    comparison = (
        verify_a(args.a_scores, tables["oracle"]) if args.a_scores else {"status": "pending"}
    )
    args.out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in tables.items():
        path = args.out / (name + ".csv")
        write_table(path, rows)
        files[path.name] = {"rows": len(rows), "sha256": digest(path)}
    paths = [
        *(receipt(prior.key(r)) for r in checks),
        *INPUTS.values(),
        Path(__file__).resolve(),
        Path(prior.__file__).resolve(),
    ]
    report = {
        "stage": "B1 sample only",
        "baseline_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "python": sys.version.split()[0],
        "command": "python3 improvement/evaluate.py --out <new-dir>"
        + (" --a-scores <A.csv>" if args.a_scores else ""),
        "input_sha256_lf": {str(f.relative_to(ROOT)): digest(f) for f in paths},
        "output": files,
        "score_tolerance_01": SCORE_TOL,
        "metric_tolerance_pp": METRIC_TOL,
        "independent_sample": "passed",
        "comparison_with_A": comparison,
        "components": len(tables["oracle"]),
        "zero_controls": sum(r["n"] for r in checks if not r["shot"]),
        "lambda_candidates": list(LAMBDAS),
        "selected_lambda": None,
        "max_score_error_01": max(
            r.get(key, 0)
            for r in checks
            for key in ("original_formula_max_abs_error", "adaptive_0_max_abs_error")
        ),
        "max_baseline_metric_error_pp": max(r["max_published_error_pp"] for r in checks),
        "max_pair_identity_error_pp": max(
            abs(r["identity_error_pp"]) for r in tables["pair_changes"]
        ),
        "sources": "Pixel metrics inherited from matched frozen heatmap groups. Hashes from C receipts.",
        "groups": checks,
    }
    (args.out / "sample_B.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print("B1 sample passed. A comparison:", comparison["status"], "Output:", args.out)


if __name__ == "__main__":
    main()
