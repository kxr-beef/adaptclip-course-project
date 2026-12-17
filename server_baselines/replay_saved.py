"""Score saved server arrays with the unchanged main-branch evaluation functions."""

import argparse
from collections import defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import resource
import statistics
import sys
import tempfile
import time

import numpy as np
from PIL import Image

from build_inputs import checked_path, load_inputs, read_json, sha256, write_inputs


UPSTREAM_COMMIT = "8e01b307a0cd9d4ad8163ee54256a8f2ea0535da"
UPSTREAM_SHA256 = "e31e89e30bd9aa2b9ba8e87aeb43b2796f896019ced862033fae0f3a2dd0b4a8"
METRICS = ("I-AUROC", "I-AUPR", "P-AUROC", "P-AUPR")
CLASSES = ("screw", "bottle", "grid")
SHOTS = (0, 1, 2, 4)


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_upstream(path):
    # Git checkout newline conversion is not a source change. Match the LF
    # blob in main and record the actual file hash alongside it.
    import hashlib
    normalized = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if normalized != UPSTREAM_SHA256:
        raise ValueError(f"Unified evaluate.py does not match the verified main commit: {path}")
    spec = importlib.util.spec_from_file_location("unified_evaluate_main", path)
    module = importlib.util.module_from_spec(spec)
    # The upstream CLI parses arguments at import time. Give it an isolated
    # scratch directory; its prepare()/run() are never called by this adapter.
    argv = sys.argv
    with tempfile.TemporaryDirectory() as unused:
        try:
            sys.argv = [str(path), "--out", unused]
            spec.loader.exec_module(module)
        finally:
            sys.argv = argv
    tied = module.validate(np.array([1, 0, 1, 0]), np.array([.9, .8, .8, .1]))
    np.testing.assert_allclose(list(tied.values()), [.875, 11/12, 5/6], rtol=0, atol=1e-12)
    return module


def unified_mask(path, size):
    # Same Pillow operations/threshold as evaluation_outputs/evaluate.py.
    with Image.open(path) as image:
        binary = image.convert("L").point(lambda v: 255 if v else 0)
        return np.asarray(binary.resize(size, Image.Resampling.BILINEAR)) > 127.5


def group_list(crosscheck):
    if crosscheck:
        return [("screw", 1, 10)]
    return [(cls, shot, seed) for cls in CLASSES for shot in SHOTS
            for seed in ((10,) if shot == 0 else (10, 20, 30))]


def mask_stack(rows, data, shape, cache):
    key = (shape, tuple(row["native_mask_path"] for row in rows))
    if key not in cache:
        masks = np.zeros(shape, dtype=np.uint8)
        for i, row in enumerate(rows):
            if row["image_label"]:
                masks[i] = unified_mask(checked_path(data, row["native_mask_path"]),
                                        (shape[-1], shape[-2]))
        cache[key] = masks
    return cache[key]


def replay(module, run, data, out, cache, record_inputs, versions):
    started = time.perf_counter()
    a, rows, provenance = load_inputs(run, data)
    labels, scores, saved_masks, maps = (
        a[k] for k in ("gt_anomalys", "pr_anomalys", "gt_masks", "pr_masks"))
    if maps.dtype != np.float32:
        raise ValueError(f"Expected float32 saved maps: {run}")
    if not (0 <= float(scores.min()) <= float(scores.max()) <= 1
            and 0 <= float(maps.min()) <= float(maps.max()) <= 1):
        raise ValueError(f"Original evaluator may apply a sigmoid to these scores: {run}")
    masks = mask_stack(rows, data, maps.shape, cache)
    altered = np.count_nonzero(masks != saved_masks, axis=(1, 2))
    for i, row in enumerate(rows):
        row["unified_mask_positive_pixels"] = int(masks[i].sum())
        row["changed_mask_pixels"] = int(altered[i])
    if record_inputs:
        write_inputs(out, rows, provenance)
        write_json(out / "actual_references.json", provenance["references"])
    original_raw = read_json(run / "official" / "metrics.json")
    original = {k.replace("-AP", "-AUPR"): v for k, v in original_raw.items()}
    if set(original) != set(METRICS):
        raise ValueError(f"Unexpected original metrics: {run}")
    image = module.validate(labels, scores)
    # As in evaluate.py, use one complete ranking for all pixels in this run.
    sorted_scores = -maps.ravel()
    sorted_scores.sort()
    pixel = module.metrics(masks, maps, sorted_scores)
    changed_count = int(altered.sum())
    on_saved = module.metrics(saved_masks, maps, sorted_scores) if changed_count else pixel
    del sorted_scores
    # Independent comparison against sklearn on one full map with both labels.
    first_defect = next(i for i, r in enumerate(rows) if r["image_label"]
                        and 0 < r["unified_mask_positive_pixels"] < masks[i].size)
    subset = module.validate(masks[first_defect].ravel(), maps[first_defect].ravel())
    unified = {f"I-{k}": v for k, v in image.items()} | {f"P-{k}": v for k, v in pixel.items()}
    detail = dict(provenance["experiment"])
    detail.update(
        query_count=len(rows),
        normal_count=int(np.count_nonzero(labels == 0)),
        anomalous_count=int(np.count_nonzero(labels == 1)),
        pooled_pixels=int(maps.size),
        saved_positive_pixels=int(saved_masks.sum()),
        unified_positive_pixels=int(masks.sum()),
        changed_mask_pixels=changed_count,
        changed_mask_images=int(np.count_nonzero(altered)),
        original=original,
        unified=unified,
        unified_on_saved_masks={f"P-{k}": v for k, v in on_saved.items()},
        comparison_pp={k: (unified[k] - original[k]) * 100 for k in METRICS},
        independent_spot_check={"array_index": first_defect, "metrics": subset},
        meta_sha256=provenance["meta_sha256"],
        inference_versions=provenance["inference_versions"],
        eval_versions=versions,
        references=provenance["references"],
        original_inference_command=provenance["original_inference_command"],
        run_dir=provenance["run_dir"],
        prediction_paths={k: v["path"] for k, v in provenance["arrays"].items()},
        seconds=time.perf_counter() - started,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    key = f"{detail['category']}_{detail['shot']}shot_seed{detail['seed']}"
    write_json(out / f"{key}.json", detail)
    if record_inputs:
        write_json(out / "original_raw_metrics.json", original_raw)
        write_json(out / "original_metrics.json", original)
        write_json(out / "unified_metrics.json", unified)
        write_csv(out / "metric_comparison.csv", [
            {"metric": k, "official_pct": original[k] * 100, "unified_pct": unified[k] * 100,
             "delta_pp": detail["comparison_pp"][k]} for k in METRICS])
    print(key, "mask_diff", changed_count, "deltas_pp", detail["comparison_pp"], flush=True)
    return detail


def flat(detail):
    result = {k: detail[k] for k in (
        "category", "shot", "seed", "query_count", "normal_count", "anomalous_count",
        "pooled_pixels", "saved_positive_pixels", "unified_positive_pixels",
        "changed_mask_pixels", "changed_mask_images",
    )}
    for k in METRICS:
        result[f"{k}_pct"] = detail["unified"][k] * 100
        result[f"official_{k}_pct"] = detail["original"][k] * 100
        result[f"delta_{k}_pp"] = detail["comparison_pp"][k]
    for k in ("I-AP", "P-AP"):
        result[f"diagnostic_{k}_pct"] = detail["unified"][k] * 100
    result.update(
        seconds=detail["seconds"], peak_rss_mib=detail["peak_rss_mib"],
        references=json.dumps(detail["references"]["paths"], ensure_ascii=False),
        meta_sha256=detail["meta_sha256"], run_dir=detail["run_dir"],
    )
    return result


def summary(results):
    groups = defaultdict(list)
    for detail in results:
        groups[detail["category"], detail["shot"]].append(detail)
    for (category, shot), rows in groups.items():
        result = {"category": category, "shot": shot, "n": len(rows)}
        for k in METRICS:
            values = [row["unified"][k] * 100 for row in rows]
            result[f"{k}_mean_pct"] = statistics.mean(values)
            result[f"{k}_sd_pp"] = statistics.stdev(values) if len(values) > 1 else ""
            if len(values) > 1:
                np.testing.assert_allclose(result[f"{k}_sd_pp"], np.std(values, ddof=1),
                                           rtol=0, atol=1e-12)
        yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--upstream-evaluator", type=Path,
                   default=Path(__file__).resolve().parents[1] / "evaluation_outputs/evaluate.py")
    p.add_argument("--eval-env-record", required=True, type=Path)
    p.add_argument("--crosscheck-only", action="store_true")
    args = p.parse_args()
    results, data = (path.resolve(strict=True) for path in (args.results, args.data))
    upstream = args.upstream_evaluator.resolve(strict=True)
    module = load_upstream(upstream)
    args.out.mkdir(parents=True, exist_ok=False)
    import PIL
    import sklearn
    versions = {
        "source_commit": UPSTREAM_COMMIT, "evaluate_py_git_blob_sha256": UPSTREAM_SHA256,
        "evaluate_py_sha256": sha256(upstream),
        "adapter_sha256": sha256(Path(__file__)),
        "input_builder_sha256": sha256(Path(__file__).with_name("build_inputs.py")),
        "evaluation_environment_sha256": sha256(args.eval_env_record),
        "python": sys.version.split()[0], "numpy": np.__version__,
        "pillow": PIL.__version__, "scikit_learn": sklearn.__version__,
    }
    write_json(args.out / "evaluation_versions.json", versions)
    write_json(args.out / "evaluation_invocation.json",
               {"command_argv": [sys.executable, *sys.argv], "cwd": str(Path.cwd())})
    result, mask_cache = [], {}
    for category, shot, seed in group_list(args.crosscheck_only):
        run = results / category / f"shot_{shot}" / f"seed_{seed}"
        result.append(replay(module, run, data, args.out, mask_cache,
                             args.crosscheck_only, versions))
    write_csv(args.out / "per_group.csv", [flat(row) for row in result])
    write_csv(args.out / "summary.csv", list(summary(result)))
    write_json(args.out / "audit.json", {
        "groups": len(result),
        "images_with_changed_masks_counted_across_groups": sum(
            row["changed_mask_images"] for row in result),
        "mask_changed_pixels_counted_across_groups": sum(row["changed_mask_pixels"] for row in result),
        "max_absolute_delta_pp": {
            k: max(abs(row["comparison_pp"][k]) for row in result) for k in METRICS},
        "sample_standard_deviation_ddof": 1,
        "zero_shot_has_no_standard_deviation": True,
    })


if __name__ == "__main__":
    main()
