"""B3. Development smoke test or separate frozen development/heldout reports."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import evaluate as b
from check_handoff_B import load
from inputs_B import CATEGORIES, FIELDS, inputs

from diagnosis.analyze_reference import identity, read

check = b.check
HERE = Path(__file__).resolve().parent
METHODS = {
    "original": "original_score",
    "fixed": "fixed_downweight",
    "no_pq": "without_pq",
    "adaptive": "adaptive_score",
}


def frozen_lambda(config, proof):
    check(
        config.get("status") == "frozen"
        and proof["passed"]
        and proof["crosscheck"]["proposal_verified"],
        "freeze required",
    )
    proposal = load(HERE / "results/validation/proposed_config.json")
    for name in ("formula", "candidate_lambdas", "selection_rule"):
        check(config[name] == proposal[name], name)
    lam = config["lambda_value"]
    check(
        lam in b.LAMBDAS and lam == proof["independent_lambda"] == proof["crosscheck"]["A_lambda"],
        "lambda",
    )
    check(
        config["fixed_weight"] == 1 / 6 and config["input_sha256_lf"] == proof["inputs_sha256_lf"],
        "freeze inputs",
    )
    for scope, cats in CATEGORIES.items():
        check(set(config[scope + "_categories"]) == set(cats), scope)
    return lam


def aligned_scores(rows, scored, k, zero, lam):
    b.aligned(scored, rows, k)
    values = {m: [] for m in METHODS}
    worst = 0.0
    for i, (x, a) in enumerate(zip(rows, scored)):
        v, t, p, m = (b.score(x[f]) for f in FIELDS)
        o = b.fuse(v, t, p, m)
        w = o[f"w_{lam}"]
        original = b.score(x["final_score"])
        check(abs(o["original_formula"] - original) <= b.SCORE_TOL, (k, i, "baseline"))
        expected = {
            **{f: float(x[f]) for f in FIELDS},
            "original_score": original,
            "zero_original": zero[i],
            "reconstructed_original": o["original_formula"],
            "fixed_weight": 1 / 6,
            "b": o["b"],
            "d": o["d"],
            "w": w,
            "g_new": o["b"] + w * (p - o["b"]),
            "adaptive_score": o[f"adaptive_{lam}"],
            "fixed_downweight": o["fixed"],
            "without_pq": o["no_pq"],
        }
        check(float(a["lambda_value"]) == lam, (k, i, "lambda"))
        for field, target in expected.items():
            err = abs(b.score(a[field]) - target)
            check(err <= 1e-12, (k, i, field, err))
            worst = max(worst, err)
        for method, field in METHODS.items():
            values[method].append(expected[field])
    return values, worst


def macro(rows):
    """Average within category first. SD across three seed-level macro means."""
    buckets = defaultdict(list)
    for r in rows:
        for shot in [r["shot"], "ALL"] if r["shot"] else [0]:
            buckets[shot, r["method"], r["seed"]].append(r)
    macro_seeds = []
    for (shot, method, seed), items in buckets.items():
        cats = sorted({r["category"] for r in items})
        out = {"category": "ALL", "shot": shot, "method": method, "seed": seed}
        for field in items[0]:
            if field.endswith(("_pct", "_pp")):
                out[field] = statistics.mean(
                    statistics.mean(r[field] for r in items if r["category"] == cat) for cat in cats
                )
        macro_seeds.append(out)
    # b.aggregate sorts shot keys, so separate the all-shot strings from integer shots.
    return [
        r
        for all_shots in (False, True)
        for r in b.aggregate([x for x in macro_seeds if (x["shot"] == "ALL") == all_shots])[0]
    ]


def analyze(scope, data, scores, lam):
    check(scope in ("development", "heldout") and lam in b.LAMBDAS, "scope or lambda")
    if scope == "heldout":
        check(
            lam
            == frozen_lambda(
                load(HERE / "config/frozen.json"),
                load(HERE / "results/validation/independent_checks.json"),
            ),
            "heldout freeze",
        )
    rows, baseline, audit, hashes = inputs(data, scope)
    scored = b.grouped(read(scores))
    check(set(scored) == {k for k in rows if k[1]}, "A group coverage")
    per, changes, zeros = [], [], {}
    field_error = metric_error = 0.0
    for k, g in sorted(rows.items()):
        c, shot, _ = k
        y = [int(x["label"]) for x in g]
        ref = baseline[k]
        if shot:
            z, zmetrics = zeros[c]
            series, err = aligned_scores(g, scored[k], k, z, lam)
            field_error = max(field_error, err)
        else:
            series = {"zero": [b.score(x["original_score"]) for x in g]}
        pixel = [float(ref[f + "_pct"]) for f in b.METRICS[2:]]
        areas = {method: (*b.metrics(y, s), *pixel) for method, s in series.items()}
        base = areas["original" if shot else "zero"]
        metric_error = max(
            metric_error, *(abs(v - float(ref[f + "_pct"])) for f, v in zip(b.METRICS, base))
        )
        check(metric_error < b.METRIC_TOL, (k, "C baseline"))
        if not shot:
            zeros[c] = series["zero"], base
        for method, s in series.items():
            info = {**identity(k), "method": method}
            record = {**info, "n": len(g), "heatmap_sha256": ref["original_heatmap_sha256"]}
            for f, v in zip(b.METRICS, areas[method]):
                record[f + "_pct"] = v
            if shot:
                for vs, source, other in [
                    ("zero", z, zmetrics),
                    ("original", series["original"], base),
                ]:
                    for f, v, before in zip(b.METRICS, areas[method], other):
                        record[f + "_vs_" + vs + "_pp"] = v - before
                    delta = record["I-AUROC_vs_" + vs + "_pp"]
                    changes.append({**info, "vs": vs, **b.compare(y, source, s, delta)})
                actual = [b.score(a[METHODS[method]]) for a in scored[k]]
                check(
                    b.compare(y, s, actual, 0)["unchanged"] == sum(y) * y.count(0),
                    (k, method, "rank mismatch"),
                )
                check(
                    all(
                        abs(u - v) < b.METRIC_TOL
                        for u, v in zip(b.metrics(y, actual), areas[method])
                    ),
                    (k, method),
                )
            per.append(record)
    summary, loss = b.aggregate(per)
    tables = {
        "per_group": per,
        "pair_changes": changes,
        "summary": summary + macro(per),
        "degradation": loss,
    }
    report = {
        "scope": scope,
        "lambda": lam,
        "passed": True,
        "input_sha256_lf": hashes,
        "A_scores_sha256_lf": b.digest(scores),
        "C_groups": len(audit),
        "few_rows": sum(map(len, scored.values())),
        "zero_rows": sum(len(v[0]) for v in zeros.values()),
        "max_field_error": field_error,
        "max_baseline_error_pp": metric_error,
        "max_pair_identity_error_pp": max(abs(r["identity_error_pp"]) for r in changes),
        "table_rows": {n: len(t) for n, t in tables.items()},
    }
    return tables, report


def smoke():
    # Exercise the real A CSV interface on development inputs only.
    import csv

    import fuse

    data = HERE / "data/development"
    scored, receipt = fuse.prepare(
        read(data / "component_scores.csv"), read(data / "zero_scores.csv"), 3
    )
    check(receipt["passed"], "A sample")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "per_image.csv"
        with path.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(scored[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(scored)
        tables, report = analyze("development", data, path, 3)
    check(len(tables["per_group"]) == 111 and len(tables["pair_changes"]) == 216, "counts")
    report.update(
        mode="development interface test only; lambda=3 fixture, no formal statistics",
        heldout_read=False,
        code_sha256_lf={
            p.name: b.digest(p)
            for p in (
                Path(__file__),
                Path(fuse.__file__),
                Path(b.__file__),
                Path(b.prior.__file__),
                HERE / "inputs_B.py",
            )
        },
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=["smoke", "development", "heldout"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scores", type=Path)
    p.add_argument("--data", type=Path)
    args = p.parse_args()
    if args.scope == "smoke":
        check(not args.scores and not args.data, "smoke uses only built-in development data")
        report = smoke()
        target = args.out
    else:
        config = HERE / "config/frozen.json"
        proof = HERE / "results/validation/independent_checks.json"
        check(
            config.is_file(), "Missing improvement/config/frozen.json. Formal scoring is disabled."
        )
        lam = frozen_lambda(load(config), load(proof))
        scope = args.scope
        tables, report = analyze(
            scope,
            args.data or HERE / "data" / scope,
            args.scores or HERE / "results" / scope / "per_image.csv",
            lam,
        )
        report.update(config_sha256=b.digest(config), proof_sha256=b.digest(proof))
        args.out.mkdir(parents=True, exist_ok=False)
        for name, rows in tables.items():
            b.write_table(args.out / (name + ".csv"), [{"scope": scope, **r} for r in rows])
        target = args.out / "metric_checks.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print("PASS", report["scope"], report["table_rows"])


if __name__ == "__main__":
    main()
