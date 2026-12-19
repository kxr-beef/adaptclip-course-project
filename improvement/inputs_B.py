"""Check C exports before scoring. Call only for the requested scope."""

from itertools import product

import evaluate as b
from check_handoff_B import load

from diagnosis.analyze_reference import identity, read

check = b.check
CATEGORIES = {
    "validation": ("carpet", "capsule"),
    "development": ("screw", "bottle", "grid"),
    "heldout": ("leather", "metal_nut", "transistor"),
}
FIELDS = ("visual_score", "textual_score", "pq_score", "map_max")


def inputs(root, scope):
    names = (
        "component_scores.csv",
        "zero_scores.csv",
        "original_metrics.csv",
        "reference_positions.csv",
    )
    files = {n: root / n for n in (*names, "meta.json", "checks.json")}
    if scope == "development":
        files["meta.json"] = b.ROOT / "server_baselines/provenance/meta.json"
    cats = CATEGORIES[scope]
    expected = set(product(cats, (1, 2, 4), (10, 20, 30)))
    zeros = {(c, 0, 10) for c in cats}
    hashes = {n: b.digest(p) for n, p in files.items()}
    receipt, meta = load(files["checks.json"]), load(files["meta.json"])
    check(
        receipt["passed"]
        and receipt["scope"] == scope
        and (scope == "heldout" or not receipt["heldout_classes_scored"])
        and not receipt["lambda_selected_or_tuned"],
        "C scope",
    )
    check(
        hashes["meta.json"] == receipt["meta"]["sha256"]
        and all(hashes[n] == receipt["outputs"][n]["sha256"] for n in names),
        "input hash",
    )
    few, zero, metrics, refs = (read(files[n]) for n in names)
    rows = b.grouped(few)
    slots = b.grouped(refs)
    published, source = b.unique(metrics), b.unique(receipt["groups"])
    check(set(rows) == set(slots) == expected and set(b.grouped(zero)) == zeros, "coverage")
    rows.update(b.grouped(zero))
    check(set(rows) == set(published) == set(source), "receipt coverage")
    audit = []
    for k, g in sorted(rows.items()):
        c, s, _ = k
        m, r = published[k], source[k]
        check(r["passed"] and r["image_paths_labels_and_order"] and r["pixel_mask_diff"] == 0, k)
        check(len(g) == len(meta["test"][c]) == r["rows"] == int(m["query_count"]), k)
        b.aligned(g, rows[c, 0, 10], k)
        for i, (x, img) in enumerate(zip(g, meta["test"][c])):
            check(
                int(x["query_index_0based"]) == i
                and x["query_relative_path"] == img["img_path"]
                and int(x["label"]) == img["anomaly"],
                (k, i),
            )
            b.score(x["map_max"])
            if s:
                check(b.score(x["final_score"]) == b.score(x["baseline_final_score"]), k)
        check(
            sum(int(x["label"]) for x in g)
            == int(m["anomalous_count"])
            == len(g) - int(m["normal_count"]),
            k,
        )
        paths = [x["reference_relative_path"] for x in slots.get(k, [])]
        check([int(x["position_1based"]) for x in slots.get(k, [])] == list(range(1, s + 1)), k)
        check(
            paths == r["reference_paths_with_replacement"]
            and set(paths) <= {x["img_path"] for x in meta["train"][c] if not x["anomaly"]},
            k,
        )
        check(m["original_heatmap_sha256"] == r["prediction_files"]["pr_masks"]["sha256"], k)
        check(m["meta_sha256"] == hashes["meta.json"], k)
        for f in b.METRICS:
            check(0 <= float(m[f + "_pct"]) <= 100 + 1e-9, (k, f))
            check(abs(float(m[f + "_pct"]) - r["metrics_pct"][f]) <= b.METRIC_TOL, (k, f))
        audit.append(
            dict(
                identity(k), n=len(g), references=paths, heatmap_sha256=m["original_heatmap_sha256"]
            )
        )
    return rows, published, audit, hashes
