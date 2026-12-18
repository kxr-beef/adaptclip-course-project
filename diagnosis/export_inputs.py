"""Export C-stage pilot or complete diagnosis tables from saved Linux arrays."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import time

import numpy as np


FIELD_VERSION = "adaptclip-diagnosis-v1"
CATEGORY, SEED, SHOT = "screw", 10, 4
CLASS_COUNTS = {"screw": (41, 119), "bottle": (20, 63), "grid": (21, 57)}
SEEDS = (10, 20, 30)
SIZE = 518
TOP_NAMES = ("top_0p1_mean", "top_0p5_mean", "top_1_mean")
TOLERANCE = 1e-12  # Scores/metrics in [0,1], not percentage points.


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def receipt(path):
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def csvfile(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def top_sizes(n):
    # Exact ceilings for percentages 0.1%, 0.5%, 1%, avoiding float rounding.
    return tuple(max(1, (n+d-1)//d) for d in (1000, 200, 100))


def map_stats(image):
    x = image.ravel()
    require(np.isfinite(x).all() and 0 <= x.min() <= x.max() <= 1,
            "Invalid final heatmap values")
    ks = top_sizes(x.size)
    part = np.partition(x, sorted({x.size-k for k in ks}))
    return {"map_max": float(x.max()), **{name: float(part[-k:].mean(dtype=np.float64))
            for name, k in zip(TOP_NAMES, ks)}}


def make_queries(data, meta, category=CATEGORY):
    rows = []
    for r in meta["test"][category]:
        p = PurePosixPath(r["img_path"])
        require(len(p.parts) == 4 and p.parts[:2] == (category, "test")
                and ".." not in p.parts and r["cls_name"] == category,
                f"Unexpected test path: {p}")
        label = r["anomaly"]
        require(label in (0, 1) and label == int(p.parts[2] != "good"),
                f"Unexpected label: {p}")
        query_id = f"{category}__{p.parts[2]}__{p.stem}"
        rows.append({"query_id": query_id, "query_relative_path":p.as_posix(), "label":label})
    require(len(rows) == len({r["query_id"] for r in rows}) ==
            len({r["query_relative_path"] for r in rows}) == sum(CLASS_COUNTS[category]),
            f"Wrong unique ID and path counts for {category}")
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    require(np.bincount(labels).tolist() == list(CLASS_COUNTS[category]),
            f"Wrong normal/anomalous counts for {category}")
    expected = np.asarray([str(data/r["query_relative_path"]) for r in rows])
    return rows, expected, labels


def array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def scores_checked(path, count):
    x = array(path)
    require(x.shape == (count,) and x.dtype == np.float32 and np.isfinite(x).all()
            and 0 <= x.min() <= x.max() <= 1, f"Invalid image scores: {path}")
    return x


def path_checked(path, expected):
    require(np.array_equal(array(path), expected), f"Query order differs: {path}")


def group_keys():
    return [(c, shot, seed) for c in CLASS_COUNTS for shot in (0, 1, 2, 4)
            for seed in (SEEDS[:1] if shot == 0 else SEEDS)]


def key(row):
    return row["category"], int(row["shot"]), int(row["seed"])


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def validate_sample(sample, images, singles):
    original_checks = read(sample/"checks.json")
    require(original_checks["passed"] and original_checks["schema"] == FIELD_VERSION,
            "Prior sample has not passed exporter validation")
    wanted = {(CATEGORY, 0, SEED), (CATEGORY, SHOT, SEED)}
    refs = set(original_checks["ordered_reference_slots"])
    subset = {
        "image_scores.csv": [row for row in images if key(row) in wanted],
        "single_reference_scores.csv": [row for row in singles if row["reference_id"] in refs],
    }
    for name, rows in subset.items():
        path = sample/name
        require(sha(path) == original_checks["output_files"][name]["sha256"],
                f"Accepted sample file changed: {path}")
        require(read_csv(path) == [{k: str(v) for k,v in row.items()} for row in rows],
                f"Full export disagrees with accepted sample rows: {name}")
    return {name: receipt(sample/name) for name in ("checks.json", *subset)}


def export(a):
    started = time.monotonic()
    p = a.server
    data, baseline, fusion = p/"data/mvtec", p/"results/v1", p/"fusion-stage/v1"
    records = fusion/"records"
    meta_path = data/"meta.json"
    meta_hash = sha(meta_path)
    plan_path = records/"reference_plan.json"
    plan_hash = sha(plan_path)
    plan = read(plan_path)
    require(plan["meta_sha256"] == meta_hash, "Phase #5 meta differs")
    predictions = records/"distributions/prediction_manifest.json"
    prediction_manifest = read(predictions)
    published_csv = p/"unified-evaluation/all_30_v2/per_group.csv"
    require(sha(published_csv) == plan["baseline_unified_csv_sha256"], "Published baseline changed")
    published_rows = read_csv(published_csv)
    published = {key(r): r for r in published_rows}
    keys = group_keys()
    require(len(published_rows) == len(published) == len(keys) == 30
            and set(published) == set(keys), "Wrong 30-group published coverage")
    groups = {key(g):g for g in plan["groups"]}
    require(len(plan["groups"]) == len(groups) == 18
            and set(groups) == {g for g in keys if g[1] in (2, 4)},
            "Wrong PR #5 group coverage")
    refs = plan["references"]
    require(len(refs) == 32 and set(refs) == set(prediction_manifest) ==
            {r for g in groups.values() for r in g["reference_ids"]},
            "Wrong PR #5 unique reference coverage")
    for g in groups.values():
        cat, shot, seed = key(g)
        paths = g["baseline_reference_paths"]
        require(len(g["reference_ids"]) == len(paths) == shot
                and [refs[r]["image"] for r in g["reference_ids"]] == paths
                and all(refs[r]["category"] == cat for r in g["reference_ids"])
                and json.loads(published[cat, shot, seed]["references"]) == paths,
                f"Reference slot order or repetitions changed: {cat}/{shot}/{seed}")
    meta = read(meta_path)
    selected = groups[CATEGORY, SHOT, SEED]
    full = a.scope == "full"
    if not full:
        keys = [(CATEGORY, 0, SEED), (CATEGORY, SHOT, SEED)]
    categories = list(dict.fromkeys(k[0] for k in keys))
    order_files = {c: fusion/"query_order"/f"{c}.json" for c in categories}
    queries = {c: make_queries(data, meta, c) for c in categories}
    for c, path in order_files.items():
        require(read(path) == queries[c][1].tolist(), f"PR #5 query order differs: {c}")
    used_groups = [groups[k] for k in keys if k in groups]
    used_refs = list(dict.fromkeys(r for g in used_groups for r in g["reference_ids"]))
    normal_refs = {c: {r["img_path"] for r in meta["train"][c] if r["anomaly"] == 0}
                   for c in categories}

    sys.path.insert(0, str(a.adapter_dir))
    from replay_saved import load_upstream
    evaluator = load_upstream(a.evaluator)
    images, singles, checks, single_sources = [], [], [], []
    for category, shot, seed in keys:
        rows, expected, labels = queries[category]
        run = baseline/category/f"shot_{shot}"/f"seed_{seed}"
        official = run/"official"
        require(all((x/"SUCCESS").is_file() for x in (run, official)), f"Incomplete group: {run}")
        cfg_path = run/"run.json"
        cfg = read(cfg_path)
        require((cfg["category"], cfg["shot"], cfg["seed"], cfg["meta_sha256"]) ==
                (category, shot, seed, meta_hash), f"Run configuration mismatch: {run}")
        require(all(cfg[k] == v for k, v in plan["inference_versions"].items()),
                f"Frozen baseline inference version differs: {run}")
        ref_path = run/"references.json"
        pub = published[category, shot, seed]
        expected_refs = json.loads(pub["references"])
        require(pub["meta_sha256"] == meta_hash and int(pub["query_count"]) == len(rows)
                and len(expected_refs) == shot and read(ref_path)["paths"] == expected_refs,
                f"Published metadata or actual reference list changed: {run}")
        paths = {n: official/f"{n}.npy" for n in ("query_paths", "gt_anomalys", "pr_anomalys", "pr_masks")}
        path_checked(paths["query_paths"], expected)
        require(np.array_equal(array(paths["gt_anomalys"]), labels), f"Labels differ: {run}")
        scores = scores_checked(paths["pr_anomalys"], len(rows))
        maps = array(paths["pr_masks"])
        require(maps.shape == (len(rows), SIZE, SIZE) and maps.dtype == np.float32,
                f"Wrong map shape/dtype: {run}")
        start = len(images)
        for i, q in enumerate(rows):
            stats = map_stats(maps[i])
            values = [stats[k] for k in ("map_max", *TOP_NAMES)]
            require(all(x+1e-12 >= y for x,y in zip(values,values[1:])),
                    f"Top means not monotone: {run} / {q['query_id']}")
            images.append({"category":category, "shot":shot, "seed":seed, **q,
                           "original_score":float(scores[i]), **stats})
        unified = evaluator.validate(labels, np.asarray([x["original_score"] for x in images[start:]]))
        metrics = {}
        for m in ("AUROC", "AUPR"):
            found, target = unified[m], float(pub["I-"+m+"_pct"])/100
            require(abs(found-target) <= TOLERANCE, f"Unified I-{m} mismatch: {run}")
            metrics["I-"+m] = {"recomputed":found, "published":target, "delta_pp":100*(found-target)}
        checks.append({"category":category, "shot":shot, "seed":seed, "rows":len(rows),
                       "reference_relative_paths":expected_refs,
                       "metrics_0_to_1":metrics,
                       "inputs":{k:receipt(v) for k,v in paths.items()} |
                                {"run":receipt(cfg_path), "references":receipt(ref_path)}})

    for ref_id in used_refs:
        ref = refs[ref_id]
        category = ref["category"]
        rows, expected, _ = queries[category]
        pred = prediction_manifest[ref_id]
        require(pred["reference"] == ref and ref_id.startswith(category+"__")
                and ref["image"] in normal_refs[category] and pred["meta_sha256"] == meta_hash
                and pred["plan_sha256"] == plan_hash
                and pred["baseline_version"] == plan["inference_versions"],
                f"Wrong single-reference identity/version: {ref_id}")
        paths = {k:Path(pred["files"][k]["path"]) for k in ("pr_anomalys", "query_paths")}
        path_checked(paths["query_paths"], expected)
        scores = scores_checked(paths["pr_anomalys"], len(rows))
        hashes = {k:receipt(v) for k,v in paths.items()}
        require(all(hashes[k] == pred["files"][k] for k in paths),
                f"Single-reference manifest digest mismatch: {ref_id}")
        for i,q in enumerate(rows):
            singles.append({"category":category, "query_id":q["query_id"], "reference_id":ref_id,
                            "reference_relative_path":ref["image"], "score":float(scores[i])})
        single_sources.append({"reference_id":ref_id, "category":category,
                               "relative_path":ref["image"], "rows":len(rows),
                               "provenance":pred["provenance"], "inputs":hashes})

    require((len(images), len(singles)) == ((3210,3371) if full else (320,640)),
            "Unexpected fixed-cohort output counts")
    require(len({(*key(r), r["query_id"]) for r in images}) == len(images)
            and len({(r["category"], r["query_id"], r["reference_id"]) for r in singles}) == len(singles),
            "Duplicated CSV keys")
    accepted = validate_sample(a.accepted_sample, images, singles) if full else None
    a.out.mkdir(parents=True, exist_ok=False)
    csvfile(a.out/"image_scores.csv", images)
    csvfile(a.out/"single_reference_scores.csv", singles)
    # Check the serialized numbers and row order, not just in-memory tables.
    with (a.out/"image_scores.csv").open(encoding="utf-8",newline="") as f:
        written = list(csv.DictReader(f))
    require(written == [{k:str(v) for k,v in r.items()} for r in images],
            "Written baseline CSV changed values or order")
    start = 0
    for check in checks:
        rows, _, labels = queries[check["category"]]
        q = written[start:start+len(rows)]
        start += len(rows)
        require([x["query_id"] for x in q] == [r["query_id"] for r in rows]
                and [x["query_relative_path"] for x in q] == [r["query_relative_path"] for r in rows]
                and [int(x["label"]) for x in q] == labels.tolist()
                and all(int(x["shot"]) == check["shot"] for x in q),
                "Written baseline CSV changed row alignment")
        reconstructed = evaluator.validate(labels, np.array([float(x["original_score"]) for x in q]))
        require(all(reconstructed[m] == check["metrics_0_to_1"]["I-"+m]["recomputed"]
                    for m in ("AUROC","AUPR")), "CSV round-trip metrics changed")
    with (a.out/"single_reference_scores.csv").open(encoding="utf-8",newline="") as f:
        written = list(csv.DictReader(f))
    require(written == [{k:str(v) for k,v in r.items()} for r in singles],
            "Written single-reference CSV changed values or order")
    info = {"passed":True, "schema":FIELD_VERSION, "source_main_commit":a.main_commit,
            "exporter_sha256":sha(Path(__file__)), "command_argv":[sys.executable,*sys.argv],
            "cwd":str(Path.cwd()), "python":sys.version.split()[0], "numpy":np.__version__,
            "evaluator":receipt(a.evaluator), "evaluator_adapter":receipt(a.adapter_dir/"replay_saved.py"),
            "meta":receipt(meta_path),
            "published_unified_csv":receipt(published_csv), "pr5_reference_plan":receipt(plan_path),
            "pr5_prediction_manifest":receipt(predictions),
            "pr5_query_orders":{c:receipt(f) for c,f in order_files.items()},
            "id_and_path_unique":True, "labels_and_order_checked":True,
            "scores_finite_and_in_unit_interval":True, "csv_round_trip_checked":True,
            "top_pixel_counts":dict(zip(TOP_NAMES,top_sizes(SIZE**2))),
            "metric_abs_tolerance_0_to_1":TOLERANCE, "baseline_groups":checks,
            "single_reference_inputs":single_sources,
            "output_rows":{"image_scores.csv":len(images), "single_reference_scores.csv":len(singles)},
            "output_files":{n:receipt(a.out/n) for n in ("image_scores.csv","single_reference_scores.csv")},
            "scope":a.scope, "network_model_inference_performed":False}
    if not full:
        info.update(query_count=160, normal=41, anomalous=119,
                    ordered_reference_slots=selected["reference_ids"],
                    pr5_query_order=receipt(order_files[CATEGORY]))
    if full:
        info.update(accepted_sample_exact_match=True, top_statistics_monotone=True,
                    max_abs_metric_delta_pp=max(abs(metric["delta_pp"]) for g in checks
                        for metric in g["metrics_0_to_1"].values()))
        write_json(a.out/"manifest.json", {
            "schema":FIELD_VERSION, "source_main_commit":a.main_commit,
            "baseline_inference_versions":plan["inference_versions"],
            "exporter_sha256":info["exporter_sha256"], "cwd":info["cwd"], "command_argv":info["command_argv"],
            "elapsed_seconds_before_receipts":time.monotonic()-started,
            "inputs":{k:info[k] for k in ("meta","published_unified_csv","pr5_reference_plan",
                                        "pr5_prediction_manifest","pr5_query_orders","evaluator",
                                        "evaluator_adapter")},
            "accepted_sample":accepted,
            "classes":{c:{"test_queries":sum(CLASS_COUNTS[c]),"normal":CLASS_COUNTS[c][0],
                "anomalous":CLASS_COUNTS[c][1],
                "baseline_groups":sum(g[0] == c for g in keys),
                "distinct_references":sum(refs[r]["category"] == c for r in used_refs),
                "image_scores_rows":sum(r["category"] == c for r in images),
                "single_reference_rows":sum(r["category"] == c for r in singles)} for c in categories},
            "baseline_groups":len(checks), "distinct_references":len(used_refs),
            "reference_occurrences":sum(len(g["reference_ids"]) for g in used_groups),
            "pr5_reference_position_table":"fusion_inputs/records/reference_positions.csv",
            "ordered_reference_groups":used_groups,
            "row_counts":info["output_rows"], "tables":info["output_files"],
            "per_source_receipts":"checks.json (baseline_groups and single_reference_inputs)",
        })
    write_json(a.out/"checks.json", info)
    print(json.dumps({k:info[k] for k in ("passed","output_rows","top_pixel_counts")}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("server","adapter-dir","evaluator","out"):
        p.add_argument("--"+k, required=True, type=Path)
    p.add_argument("--main-commit", required=True)
    p.add_argument("--scope", choices=("sample","full"), default="sample")
    p.add_argument("--accepted-sample", type=Path,
                   help="Required for full mode: original server sample directory")
    a = p.parse_args()
    require(re.fullmatch(r"[0-9a-f]{40}",a.main_commit), "Provide the exact source main commit")
    for k in ("server","adapter_dir","evaluator","out"):
        setattr(a,k,getattr(a,k).resolve())
    require(a.out.is_relative_to(a.server/"diagnosis-stage"), "Use a new output under diagnosis-stage/")
    require(a.scope != "full" or a.accepted_sample is not None, "Full mode requires --accepted-sample")
    if a.accepted_sample is not None:
        a.accepted_sample = a.accepted_sample.resolve(strict=True)
    export(a)


if __name__ == "__main__":
    main()
