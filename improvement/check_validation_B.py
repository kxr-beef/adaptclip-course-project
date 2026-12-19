"""B2 validation only. Run from repo root with --out pointing to a new JSON file."""

import argparse
import json
import statistics
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import evaluate as b
from check_handoff_B import C, fetch, load
from inputs_B import CATEGORIES, FIELDS, inputs

from diagnosis.analyze_reference import identity, read

check = b.check
CATS = {"carpet": 117, "capsule": 132}
GROUPS = set(product(CATS, (1, 2, 4), (10, 20, 30)))
ZERO = {(c, 0, 10) for c in CATS}
METHODS = ("original", "fixed", "no_pq")
CANDIDATES = {f"adaptive_{x}": x for x in (0, 1, 3, 5, 10)}

PROPOSAL = "44e81be66573b67f8bf602f016f3ebaf1d01de85"


def exact_roc(y, s):
    pos = [v for v, z in zip(s, y) if z]
    neg = [v for v, z in zip(s, y) if not z]
    return Fraction(50 * sum((a > b) * 2 + (a == b) for a in pos for b in neg), len(pos) * len(neg))


def choose(means):
    check(set(means) == set(CANDIDATES.values()), "lambda grid")
    return min(means, key=lambda lam: (-means[lam], lam))


def evaluate(rows, published):
    results, exact, errors = [], {}, {}
    zeros = {}
    for k, g in sorted(rows.items()):
        c, shot, _ = k
        m = published[k]
        y = [int(x["label"]) for x in g]
        saved = [b.score(x["final_score" if shot else "original_score"]) for x in g]
        base = b.metrics(y, saved)
        errors["published_pp"] = max(
            errors.get("published_pp", 0),
            *(abs(v - float(m[f + "_pct"])) for f, v in zip(b.METRICS, base)),
        )
        scores = {"zero": saved}
        if shot:
            vals = [b.fuse(*(x[f] for f in FIELDS)) for x in g]

            scores = {
                method: [x["original_formula" if method == "original" else method] for x in vals]
                for method in (*METHODS, *CANDIDATES)
            }
            scores["original"] = saved
            for i, x in enumerate(vals):
                check(all(x[f"w_{a}"] >= x[f"w_{d}"] for a, d in zip(b.LAMBDAS, b.LAMBDAS[1:])), k)
                check(abs(x["original_formula"] - x["adaptive_0"]) < 1e-14, k)
                errors["saved_score"] = max(
                    errors.get("saved_score", 0),
                    abs(x["original_formula"] - saved[i]),
                    abs(x["adaptive_0"] - saved[i]),
                )
        for method, s in scores.items():
            roc, pr = b.metrics(y, s)
            area = exact_roc(y, s)
            check(abs(float(area) - roc) < 1e-10, k)
            exact[k, method] = area
            if method in ("original", "adaptive_0"):
                check(max(abs(roc - base[0]), abs(pr - base[1])) < b.METRIC_TOL, (k, method))
            if not shot:
                zeros[c] = roc, pr
            record = {
                **identity(k),
                "method": method,
                "n": len(y),
                "I-AUROC_pct": roc,
                "I-AUPR_pct": pr,
            }
            for f in b.METRICS[2:]:
                record[f + "_pct"] = float(m[f + "_pct"])
            if shot:
                for f, v, orig, z in zip(b.METRICS, (roc, pr), base, zeros[c]):
                    record[f + "_vs_original_pp"] = v - orig
                    record[f + "_vs_zero_pp"] = v - z
            results.append(record)
    check(errors["saved_score"] <= b.SCORE_TOL and errors["published_pp"] <= b.METRIC_TOL, errors)
    return results, exact, errors


def summarize(results, exact):
    table = []
    means = {}
    for cat in ("ALL", *CATS):
        keys = sorted(k for k in GROUPS if cat == "ALL" or k[0] == cat)
        for method in (*METHODS, *CANDIDATES):
            area = statistics.mean(exact[k, method] for k in keys)
            base = statistics.mean(exact[k, "original"] for k in keys)
            pr = statistics.mean(
                r["I-AUPR_pct"]
                for r in results
                if r["method"] == method and (cat == "ALL" or r["category"] == cat)
            )
            if method == "original":
                base_pr = pr
            if cat == "ALL" and method in CANDIDATES:
                means[CANDIDATES[method]] = area
            table.append(
                {
                    "category": cat,
                    "method": method,
                    "lambda": CANDIDATES.get(method),
                    "groups": len(keys),
                    "I-AUROC_pct": float(area),
                    "I-AUPR_pct": pr,
                    "I-AUROC_vs_original_pp": float(area - base),
                    "I-AUPR_vs_original_pp": pr - base_pr,
                }
            )
    return table, choose(means), means


def compare_a(root, results, table, winner, hashes):
    paths = {
        name: fetch(root, PROPOSAL, "results/validation/" + name)
        for name in ("per_group.csv", "candidates.csv", "proposed_config.json")
    }
    config = load(paths["proposed_config.json"])
    check(config["input_sha256_lf"] == hashes, "A input hashes")
    check(
        config["candidate_lambdas"] == list(b.LAMBDAS) and config["fixed_weight"] == 1 / 6,
        "candidate grid or fixed weight",
    )
    for scope, cats in CATEGORIES.items():
        check(config[scope + "_categories"] == list(cats), scope)
    check(
        config["formula"] == "b=(v+t)/2; d=abs(p-b); w=exp(-lambda*d)/3; S=H((1-w)*b+w*p,m)",
        "formula",
    )
    check(
        config["selection_rule"]
        == "maximize unrounded equal-weight mean I-AUROC across 18 validation few-shot groups; exact ties choose smaller lambda",
        "selection rule",
    )
    pending = {(b.prior.key(r), r["method"]): r for r in results}
    worst = {f: 0.0 for f in b.METRICS}
    for r in read(paths["per_group.csv"]):
        method = r["method"]
        if method == "adaptive":
            method += "_" + r["lambda_value"]
        else:
            check(not r["lambda_value"] and method in (*METHODS, "zero"), method)
        k = b.prior.key(r), method
        q = pending.pop(k, None)
        check(q is not None and int(r["n"]) == q["n"], ("extra/duplicate/count", k))
        for f in b.METRICS:
            d = abs(q[f + "_pct"] - float(r[f.replace("-", "_") + "_pct"]))
            check(d < b.METRIC_TOL, (k, f, d))
            worst[f] = max(worst[f], d)
    check(not pending, "missing groups")
    lookup = {(r["category"], r["lambda"]): r for r in table if r["lambda"] is not None}
    am = {}
    delta = 0.0
    for r in read(paths["candidates.csv"]):
        lam = int(r["lambda_value"])
        check(lam not in am and lam in b.LAMBDAS and int(r["groups"]) == 18, "candidate coverage")
        am[lam] = float(r["I_AUROC_mean_pct"])
        for c, f in [("ALL", "I-AUROC"), ("ALL", "I-AUPR"), *((c, "I-AUROC") for c in CATS)]:
            field = ("" if c == "ALL" else c + "_") + f.replace("-", "_") + "_mean_pct"
            d = abs(float(r[field]) - lookup[c, lam][f + "_pct"])
            check(d < b.METRIC_TOL, (lam, field))
            delta = max(delta, d)
        if lam == winner:
            check(
                all(float(config["selected_result"][k]) == float(v) for k, v in r.items()),
                "selected result",
            )
    check(choose(am) == winner == config["lambda_value"], "selection mismatch")
    return {
        "A_commit": PROPOSAL,
        "files_sha256_lf": {n: b.digest(p) for n, p in paths.items()},
        "input_hashes_matched": len(hashes),
        "rows_matched": len(results),
        "max_group_error_pp": worst,
        "max_candidate_error_pp": delta,
        "A_lambda": config["lambda_value"],
        "proposal_verified": True,
    }


def run(out):
    rows, published, audit, hashes = inputs(b.ROOT / "improvement/data/validation", "validation")
    check(all(len(g) == CATS[k[0]] for k, g in rows.items()), "query counts")
    results, exact, errors = evaluate(rows, published)
    table, winner, means = summarize(results, exact)
    with TemporaryDirectory() as tmp:
        cross = compare_a(Path(tmp), results, table, winner, hashes)
    report = {
        "passed": True,
        "scope": "auxiliary validation only; B verification, freeze pending",
        "C_commit": C,
        "inputs_sha256_lf": hashes,
        "code_sha256_lf": {
            p.name: b.digest(p)
            for p in [
                Path(__file__),
                Path(b.__file__),
                Path(b.prior.__file__),
                Path(__file__).with_name("inputs_B.py"),
            ]
        },
        "python": sys.version.split()[0],
        "groups": audit,
        "component_rows": sum(len(rows[k]) for k in GROUPS),
        "zero_rows": sum(len(rows[k]) for k in ZERO),
        "tolerances": {"score": b.SCORE_TOL, "metric_pp": b.METRIC_TOL},
        "max_errors": errors,
        "crosscheck": cross,
        "rule": "Maximize exact mean I-AUROC over 2 x 3 x 3 equal groups, smaller lambda on tie. Trapezoidal I-AUPR and controls excluded.",
        "weights": "exp(-lambda*abs(p-(v+t)/2))/3; fixed 1/6; no_pq 0; original 1/3. Pixel metrics copied from matched C heatmap records.",
        "exact_mean_auroc_pct": {str(k): str(v) for k, v in means.items()},
        "independent_lambda": winner,
        "improvement_observed_on_validation": means[winner] > means[0],
        "comparison": table,
        "per_group": results,
    }
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(winner, errors, cross)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
