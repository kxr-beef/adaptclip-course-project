"""Validate AdaptCLIP array inputs and map each row to native MVTec ground truth."""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np


ARRAY_NAMES = ("query_paths", "gt_anomalys", "pr_anomalys", "gt_masks", "pr_masks")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_path(root, value):
    relative = PurePosixPath(value)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts or "\\" in value:
        raise ValueError(f"Invalid metadata path: {value!r}")
    path = (root / relative.as_posix()).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Metadata path outside data directory or not a file: {path}")
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_inputs(run, root):
    run, root = run.resolve(strict=True), root.resolve(strict=True)
    original = run / "official"
    for folder in (run, original):
        if not (folder / "SUCCESS").is_file():
            raise RuntimeError(f"No SUCCESS marker: {folder}")
    config = read_json(run / "run.json")
    category = config["category"]
    meta_path = root / "meta.json"
    meta_sha = sha256(meta_path)
    if config["meta_sha256"] != meta_sha:
        raise RuntimeError(f"Dataset metadata mismatch for {run}")
    meta = read_json(meta_path)
    samples = {}
    for item in meta["test"][category]:
        image = checked_path(root, item["img_path"])
        if image in samples or item["cls_name"] != category:
            raise ValueError(f"Invalid or repeated metadata query: {image}")
        samples[image] = item
    paths = {key: original / f"{key}.npy" for key in ARRAY_NAMES}
    arrays = {key: np.load(path, mmap_mode="r", allow_pickle=False)
              for key, path in paths.items()}
    n = len(samples)
    size = config["fixed_settings"]["image_size"]
    for key in ARRAY_NAMES:
        expected = (n, size, size) if key.endswith("_masks") else (n,)
        if arrays[key].shape != expected:
            raise ValueError(f"{key} shape {arrays[key].shape}; expected {expected}")
    for key in ("pr_anomalys", "pr_masks"):
        if not np.issubdtype(arrays[key].dtype, np.floating):
            raise ValueError(f"Expected floating-point predictions: {key}")
    seen = set()
    rows = []
    for i, value in enumerate(arrays["query_paths"]):
        image = Path(str(value)).resolve(strict=True)
        if image not in samples or image in seen:
            raise ValueError(f"Unexpected or repeated saved query at array index {i}: {image}")
        item = samples[image]
        seen.add(image)
        y = item["anomaly"]
        if y not in (0, 1) or y != arrays["gt_anomalys"][i]:
            raise ValueError(f"Image label changed for {image}")
        if y:
            checked_path(root, item["mask_path"])
        elif item.get("mask_path"):
            raise ValueError(f"Unexpected mask on normal image: {image}")
        mask = arrays["gt_masks"][i]
        if not np.isin(mask, (0, 1)).all() or (not y and np.any(mask)):
            raise ValueError(f"Invalid original binary ground truth on {image}")
        if not np.isfinite(arrays["pr_anomalys"][i]) or not np.isfinite(arrays["pr_masks"][i]).all():
            raise ValueError(f"Nonfinite saved prediction on {image}")
        rows.append({
            "array_index": i,
            "image_path": item["img_path"],
            "native_mask_path": item["mask_path"] or "",
            "image_label": y,
            "saved_image_score": float(arrays["pr_anomalys"][i]),
            "original_mask_positive_pixels": int(np.count_nonzero(mask)),
        })
    refs = read_json(run / "references.json")
    normal_refs = {item["img_path"] for item in meta["train"][category] if item["anomaly"] == 0}
    if len(refs["paths"]) != config["shot"] or any(ref not in normal_refs for ref in refs["paths"]):
        raise ValueError(f"Invalid reference list: {run}")
    provenance = {
        "experiment": {k: config[k] for k in ("category", "shot", "seed")},
        "run_dir": str(run),
        "dataset_root": str(root),
        "meta_sha256": meta_sha,
        "inference_versions": {k: config[k] for k in (
            "source_sha256", "runner_sha256", "weights_manifest_sha256", "environment_sha256",
        )},
        "original_inference_command": config["command"],
        "references": refs,
        "arrays": {k: dict(path=str(paths[k]), shape=list(arrays[k].shape),
                           dtype=str(arrays[k].dtype)) for k in ARRAY_NAMES},
    }
    return arrays, rows, provenance


def write_inputs(output, rows, provenance):
    output.mkdir(parents=True, exist_ok=True)
    for info in provenance["arrays"].values():
        info["sha256"] = sha256(Path(info["path"]))
    with (output / "input_manifest.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "input_provenance.json").open("x", encoding="utf-8") as f:
        json.dump(provenance, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args()
    _, rows, provenance = load_inputs(a.run, a.data)
    write_inputs(a.output, rows, provenance)


if __name__ == "__main__":
    main()
