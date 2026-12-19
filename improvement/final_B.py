"""Rebuild both frozen cohorts, verify A's tables, and produce descriptive summaries."""

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import evaluate as b
import evaluate_cross_category as cross
from check_handoff_B import fetch, load

from diagnosis.analyze_reference import key, read

BASE = Path(__file__).resolve().parent
R = BASE / "results"
SCOPES = ("development", "heldout")
A_FINAL = "405a59e4cb7dbe97dd74ff063d11abaae3aff452"
EPS = 1e-9
check = b.check
KEYS = {
    "per_group": "shot seed method",
    "summary": "shot method",
    "degradation": "shot method metric",
    "ablation_deltas": "shot control metric",
    "pair_changes": "shot seed method vs",
}


def compare(name, left, right):
    fields = ("scope category " + KEYS[name]).split()

    def index(rows):
        out = {tuple(str(r[f]) for f in fields): r for r in rows}
        check(len(out) == len(rows), (name, "duplicate"))
        return out

    a, z = index(left), index(right)
    check(a.keys() == z.keys(), (name, "missing rows"))
    worst = changed = 0
    for k, x in a.items():
        y = z[k]
        check(
            x.keys() <= y.keys() and all(y[f] == "" for f in y.keys() - x.keys()),
            (name, k, "schema"),
        )
        for f, v in x.items():
            s = "" if v is None else str(v)
            if s == y[f]:
                continue
            diff = abs(float(s) - float(y[f]))
            check(diff <= EPS, (name, k, f, diff))
            changed += int(diff != 0)
            worst = max(worst, diff)
    return {"rows": len(a), "different_numeric_cells": changed, "max_abs_difference": worst}


def rebuild(scope, lam):
    data = BASE / "data" / scope
    scores = R / scope / "per_image.csv"
    tables, receipt = cross.analyze(scope, data, scores, lam)
    receipt.update(
        config_sha256=b.digest(BASE / "config/frozen.json"),
        proof_sha256=b.digest(R / "validation/independent_checks.json"),
    )
    src = load(R / scope / "checks.json")
    check(
        src["passed"]
        and src["lambda_value"] == lam
        and src["fixed_weight"] == 1 / 6
        and src["input_sha256_lf"] == receipt["input_sha256_lf"]
        and src["frozen_config_sha256_lf"] == receipt["config_sha256"],
        scope,
    )
    checks = {}
    for folder in ("B_" + scope, "A_" + scope + "_check"):
        folder_path = R / folder
        check(load(folder_path / "metric_checks.json") == receipt, (scope, folder, "receipt"))
        checks[folder] = {
            n: compare(n, [{"scope": scope, **x} for x in t], read(folder_path / (n + ".csv")))
            for n, t in tables.items()
        }
    return tables, checks


def bucket(rows):
    out = defaultdict(list)
    for r in rows:
        for scope in (r["scope"], "combined"):
            for cat in (r["category"], "ALL"):
                for shot in [r["shot"], "ALL"] if r["shot"] else [0]:
                    out[scope, cat, shot].append(r)
    return out


def aggregate(per, pairs):
    summary, losses, ablation, rank = [], [], [], []
    for (scope, cat, shot), group in bucket(per).items():
        header = {"scope": scope, "category": cat, "shot": shot}
        by_method = defaultdict(dict)
        for r in group:
            by_method[r["method"]][key(r)] = r
        for method, items in by_method.items():
            info = {**header, "method": method}
            rec = {**info, "groups": len(items)}
            for f in b.METRICS:
                col = f + "_pct"
                seeds = defaultdict(list)
                for k, x in items.items():
                    seeds[k[2]].append(x[col])
                check(set(seeds) == ({10, 20, 30} if shot else {10}), info)
                means = [st.mean(v) for v in seeds.values()]
                rec[col + "_mean"] = st.mean(means)
                rec[col + "_sd_pp"] = st.stdev(means) if shot else None
                if shot and f in b.METRICS[:2]:
                    diffs = [x[f + "_vs_zero_pp"] for x in items.values()]
                    neg = [-x for x in diffs if x < -EPS]
                    losses.append(
                        {
                            **info,
                            "metric": f,
                            "n_groups": len(items),
                            "below_zero": len(neg),
                            "mean_loss_pp": st.mean(neg) if neg else None,
                            "max_loss_pp": max(neg, default=None),
                        }
                    )
                    if method != "adaptive":
                        other = by_method["adaptive"]
                        check(items.keys() == other.keys(), info)
                        ds = [other[k][col] - x[col] for k, x in items.items()]
                        ablation.append(
                            {
                                **header,
                                "control": method,
                                "metric": f,
                                "groups": len(ds),
                                "mean_delta_pp": st.mean(ds),
                                "wins": sum(d > EPS for d in ds),
                                "ties": sum(abs(d) <= EPS for d in ds),
                                "losses": sum(d < -EPS for d in ds),
                            }
                        )
            summary.append(rec)
    for (scope, cat, shot), group in bucket(pairs).items():
        sets = defaultdict(list)
        for r in group:
            sets[r["method"], r["vs"]].append(r)
        for (method, vs), items in sets.items():
            total = {
                f: sum(x[f] for x in items)
                for f in (
                    "pairs",
                    "improved",
                    "degraded",
                    "unchanged",
                    "half_up",
                    "half_down",
                    "gain_credit",
                    "loss_credit",
                )
            }
            check(
                total["pairs"] == sum(total[f] for f in ("improved", "degraded", "unchanged")),
                "pairs",
            )
            rank.append(
                {
                    "scope": scope,
                    "category": cat,
                    "shot": shot,
                    "method": method,
                    "vs": vs,
                    "groups": len(items),
                    **total,
                    "net_credit": total["gain_credit"] - total["loss_credit"],
                    "mean_group_delta_pp": st.mean(x["delta_pp"] for x in items),
                }
            )
    return {
        "per_group": per,
        "summary": summary,
        "degradation": losses,
        "ablation_deltas": ablation,
        "pair_summary": rank,
    }


def select_cases(pairs):
    scores, refs, heatmaps = {}, {}, {}
    for scope in SCOPES:
        scores.update(b.grouped(read(R / scope / "per_image.csv")))
        refs.update(b.grouped(read(BASE / "data" / scope / "reference_positions.csv")))
        heatmaps.update(b.unique(read(BASE / "data" / scope / "original_metrics.csv")))
    changes = {key(x): x for x in pairs if x["vs"] == "original" and x["method"] == "adaptive"}
    output = []
    # Development pairs were documented before the heldout results.
    for cat, direction, old, why in [
        (
            "grid",
            1,
            (2, 10, "grid__glue__000", "grid__good__003"),
            "正常图 PQ 偏高，降权后正常图降分更多。",
        ),
        (
            "bottle",
            -1,
            (1, 20, "bottle__contamination__009", "bottle__good__001"),
            "正常图 PQ 低分原本有用，降权后正常图上升更多。",
        ),
        ("metal_nut", 1, None, "异常图 PQ 远低于视觉文本均值，降权后异常图上升更多。"),
        ("transistor", -1, None, "正常图 PQ 低分被削弱，正常图升幅超过异常图。"),
    ]:
        k = (
            (cat, *old[:2])
            if old
            else min(
                (k for k in changes if k[0] == cat),
                key=lambda k: (-direction * changes[k]["delta_pp"], k),
            )
        )
        g = scores[k]

        def margin(a, n, f):
            return float(a[f]) - float(n[f])

        candidates = []
        for a in g:
            if a["label"] != "1":
                continue
            for n in g:
                if n["label"] != "0":
                    continue
                if old and (a["query_id"], n["query_id"]) != old[2:]:
                    continue
                before = margin(a, n, "original_score")
                after = margin(a, n, "adaptive_score")
                if direction * after > 0 > direction * before:
                    candidates.append((abs(after - before), a, n, before, after))
        _, a, n, before, after = min(
            candidates, key=lambda t: (-t[0], t[1]["query_id"], t[2]["query_id"])
        )
        change = changes[k]
        check(direction * change["delta_pp"] > 0, k)
        for x, y in ((a, n), (n, a)):
            output.append(
                {
                    "case": cat,
                    "outcome": "improved" if direction == 1 else "degraded",
                    "scope": change["scope"],
                    **x,
                    "paired_id": y["query_id"],
                    "reference_paths": json.dumps(
                        [ref["reference_relative_path"] for ref in refs[k]]
                    ),
                    "heatmap_sha256": heatmaps[k]["original_heatmap_sha256"],
                    "original_margin": before,
                    "adaptive_margin": after,
                    "fixed_margin": margin(a, n, "fixed_downweight"),
                    "no_pq_margin": margin(a, n, "without_pq"),
                    "group_improved": change["improved"],
                    "group_degraded": change["degraded"],
                    "group_delta_pp": change["delta_pp"],
                    "selection": "B_development"
                    if old
                    else "extreme group then largest strict flip",
                    "observation": why,
                }
            )
    return output


def run(out):
    config = load(BASE / "config/frozen.json")
    lam = cross.frozen_lambda(config, load(R / "validation/independent_checks.json"))
    check(
        config["independent_verification_sha256_lf"]
        == b.digest(R / "validation/independent_checks.json"),
        "proof",
    )
    for f, h in config["code_sha256_lf"].items():
        check(b.digest(b.ROOT / f) == h, f)
    per, pairs, checks = [], [], {}
    for scope in SCOPES:
        t, checks[scope] = rebuild(scope, lam)
        for target, name in [(per, "per_group"), (pairs, "pair_changes")]:
            target.extend({"scope": scope, **x} for x in t[name])
    check(len(per) == 222 and len(pairs) == 432, "coverage")
    tables = aggregate(per, pairs)
    tables["case_analysis"] = select_cases(pairs)
    with TemporaryDirectory() as tmp:
        files = {
            n: fetch(Path(tmp), A_FINAL, "results/A_final/" + n)
            for n in (
                "checks.json",
                "per_group.csv",
                "summary.csv",
                "ablation_deltas.csv",
                "degradation.csv",
            )
        }
        receipt = load(files["checks.json"])
        check(
            not receipt["validation_included"] and receipt["comparison_tolerance_pp"] == EPS,
            "protocol",
        )
        for f, h in receipt["source_sha256_lf"].items():
            check(b.digest(BASE / f.replace(chr(92), "/")) == h, f)
        checks["A_final"] = {
            p.stem: compare(p.stem, tables[p.stem], read(p))
            for p in files.values()
            if p.suffix == ".csv"
        }
        hashes = {n: b.digest(p) for n, p in files.items()}
    out.mkdir(parents=True, exist_ok=False)
    for n, t in tables.items():
        b.write_table(out / (n + ".csv"), t)
    report = {
        "passed": True,
        "lambda": lam,
        "frozen_sha256": b.digest(BASE / "config/frozen.json"),
        "analysis_script_sha256": b.digest(Path(__file__)),
        "A_final_commit": A_FINAL,
        "A_final_sha256": hashes,
        "frozen_code_and_receipts_verified": True,
        "validation_included": False,
        "tolerance_pp": EPS,
        "checks": checks,
        "output_sha256": {n: b.digest(out / (n + ".csv")) for n in tables},
    }
    (out / "final_checks.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print("PASS", checks["A_final"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
