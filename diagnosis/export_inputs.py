"""Export the C-stage pilot from saved Linux server arrays; no inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys

import numpy as np


FIELD_VERSION = "adaptclip-diagnosis-v1"
CATEGORY, SEED, SHOT = "screw", 10, 4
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


def make_queries(data, meta):
    rows = []
    for r in meta["test"][CATEGORY]:
        p = PurePosixPath(r["img_path"])
        require(len(p.parts) == 4 and p.parts[:2] == (CATEGORY, "test")
                and ".." not in p.parts and r["cls_name"] == CATEGORY,
                f"Unexpected test path: {p}")
        label = r["anomaly"]
        require(label in (0, 1) and label == int(p.parts[2] != "good"),
                f"Unexpected label: {p}")
        query_id = f"{CATEGORY}__{p.parts[2]}__{p.stem}"
        rows.append({"query_id": query_id, "query_relative_path":p.as_posix(), "label":label})
    require(len(rows) == len({r["query_id"] for r in rows}) ==
            len({r["query_relative_path"] for r in rows}) == 160,
            "Expected exactly 160 unique IDs and paths")
    labels = np.asarray([r["label"] for r in rows], dtype=np.int64)
    require(np.bincount(labels).tolist() == [41, 119], "Wrong normal/anomalous counts")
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


def export(a):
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
    with published_csv.open(encoding="utf-8-sig", newline="") as f:
        published = {(r["category"], int(r["shot"]), int(r["seed"])): r for r in csv.DictReader(f)}
    meta = read(meta_path)
    rows, expected, labels = make_queries(data, meta)
    fusion_order = fusion/"query_order/screw.json"
    require(read(fusion_order) == expected.tolist(), "Phase #5 query order differs")
    selected = next(g for g in plan["groups"] if (g["category"], g["shot"], g["seed"]) ==
                    (CATEGORY, SHOT, SEED))

    sys.path.insert(0, str(a.adapter_dir))
    from replay_saved import load_upstream
    evaluator = load_upstream(a.evaluator)
    images, singles, checks, single_sources = [], [], [], []
    for shot in (0, SHOT):
        run = baseline/CATEGORY/f"shot_{shot}"/f"seed_{SEED}"
        official = run/"official"
        require(all((x/"SUCCESS").is_file() for x in (run, official)), f"Incomplete group: {run}")
        cfg_path = run/"run.json"
        cfg = read(cfg_path)
        require((cfg["category"], cfg["shot"], cfg["seed"], cfg["meta_sha256"]) ==
                (CATEGORY, shot, SEED, meta_hash), f"Run configuration mismatch: {run}")
        require(all(cfg[k] == v for k, v in plan["inference_versions"].items()),
                f"Frozen baseline inference version differs: {run}")
        ref_path = run/"references.json"
        expected_refs = [] if shot == 0 else selected["baseline_reference_paths"]
        require(read(ref_path)["paths"] == expected_refs, f"Actual reference list changed: {run}")
        paths = {n: official/f"{n}.npy" for n in ("query_paths", "gt_anomalys", "pr_anomalys", "pr_masks")}
        path_checked(paths["query_paths"], expected)
        require(np.array_equal(array(paths["gt_anomalys"]), labels), f"Labels differ: {run}")
        scores = scores_checked(paths["pr_anomalys"], len(rows))
        maps = array(paths["pr_masks"])
        require(maps.shape == (len(rows), SIZE, SIZE) and maps.dtype == np.float32,
                f"Wrong map shape/dtype: {run}")
        start = len(images)
        for i, q in enumerate(rows):
            images.append({"category": CATEGORY, "shot":shot, "seed":SEED, **q,
                           "original_score":float(scores[i]), **map_stats(maps[i])})
        unified = evaluator.validate(labels, np.asarray([x["original_score"] for x in images[start:]]))
        pub = published[(CATEGORY, shot, SEED)]
        metrics = {}
        for m in ("AUROC", "AUPR"):
            found, target = unified[m], float(pub["I-"+m+"_pct"])/100
            require(abs(found-target) <= TOLERANCE, f"Unified I-{m} mismatch: {run}")
            metrics["I-"+m] = {"recomputed":found, "published":target, "delta_pp":100*(found-target)}
        checks.append({"category":CATEGORY, "shot":shot, "seed":SEED, "rows":len(rows),
                       "metrics_0_to_1":metrics,
                       "inputs":{k:receipt(v) for k,v in paths.items()} |
                                {"run":receipt(cfg_path), "references":receipt(ref_path)}})

    for ref_id in dict.fromkeys(selected["reference_ids"]):
        ref = plan["references"][ref_id]
        pred = prediction_manifest[ref_id]
        require(pred["reference"] == ref and ref["category"] == CATEGORY
                and ref_id.startswith(CATEGORY+"__") and pred["meta_sha256"] == meta_hash
                and pred["plan_sha256"] == plan_hash, f"Wrong single-reference identity: {ref_id}")
        paths = {k:Path(pred["files"][k]["path"]) for k in ("pr_anomalys", "query_paths")}
        path_checked(paths["query_paths"], expected)
        scores = scores_checked(paths["pr_anomalys"], len(rows))
        hashes = {k:receipt(v) for k,v in paths.items()}
        require(all(hashes[k] == pred["files"][k] for k in paths),
                f"Single-reference manifest digest mismatch: {ref_id}")
        for i,q in enumerate(rows):
            singles.append({"category":CATEGORY, "query_id":q["query_id"], "reference_id":ref_id,
                            "reference_relative_path":ref["image"], "score":float(scores[i])})
        single_sources.append({"reference_id":ref_id, "relative_path":ref["image"],
                               "provenance":pred["provenance"], "inputs":hashes})

    require(len(images) == 320 and len(singles) == len(rows)*len(set(selected["reference_ids"])),
            "Unexpected output counts")
    a.out.mkdir(parents=True, exist_ok=False)
    csvfile(a.out/"image_scores.csv", images)
    csvfile(a.out/"single_reference_scores.csv", singles)
    # Check the serialized numbers and row order, not just in-memory tables.
    with (a.out/"image_scores.csv").open(encoding="utf-8",newline="") as f:
        written = list(csv.DictReader(f))
    for start, check in zip((0,160),checks):
        q = written[start:start+len(rows)]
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
            "evaluator":receipt(a.evaluator), "meta":receipt(meta_path),
            "published_unified_csv":receipt(published_csv), "pr5_reference_plan":receipt(plan_path),
            "pr5_prediction_manifest":receipt(predictions), "pr5_query_order":receipt(fusion_order),
            "query_count":len(rows), "normal":41, "anomalous":119,
            "id_and_path_unique":True, "labels_and_order_checked":True,
            "scores_finite_and_in_unit_interval":True, "csv_round_trip_checked":True,
            "top_pixel_counts":dict(zip(TOP_NAMES,top_sizes(SIZE**2))),
            "metric_abs_tolerance_0_to_1":TOLERANCE, "baseline_groups":checks,
            "ordered_reference_slots":selected["reference_ids"], "single_reference_inputs":single_sources,
            "output_rows":{"image_scores.csv":len(images), "single_reference_scores.csv":len(singles)},
            "output_files":{n:receipt(a.out/n) for n in ("image_scores.csv","single_reference_scores.csv")},
            "network_model_inference_performed":False,
            "full_export_gate":"Hold until A and B confirm the sample."}
    with (a.out/"checks.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k:info[k] for k in ("passed","output_rows","top_pixel_counts")}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("server","adapter-dir","evaluator","out"):
        p.add_argument("--"+k, required=True, type=Path)
    p.add_argument("--main-commit", required=True)
    a = p.parse_args()
    require(re.fullmatch(r"[0-9a-f]{40}",a.main_commit), "Provide the exact source main commit")
    for k in ("server","adapter_dir","evaluator","out"):
        setattr(a,k,getattr(a,k).resolve())
    require(a.out.is_relative_to(a.server/"diagnosis-stage"), "Use a new output under diagnosis-stage/")
    export(a)


if __name__ == "__main__":
    main()
