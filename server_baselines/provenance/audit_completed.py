"""Verify saved baseline outputs and actual reference selection after the run."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_recorded import PREDICTIONS, REFERENCE_PCT, matrix, sha


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(results, data):
    meta = read(data / "meta.json")
    digest = sha(data / "meta.json")
    cohort = ["acceptance", "screw-few", "expansion"]
    checks = [group for phase in cohort for group in matrix(phase)]
    versions = set()
    draws_with_duplicates = []
    total_bytes = 0
    for cls, shot, seed in checks:
        run = results / cls / f"shot_{shot}" / f"seed_{seed}"
        artifacts = run / "official"
        check(all((p / "SUCCESS").is_file() for p in (run, artifacts)),
              f"Missing completion marker: {run}")
        cfg = read(run / "run.json")
        check((cfg["category"], cfg["shot"], cfg["seed"]) == (cls, shot, seed),
              f"Wrong run configuration: {run}")
        check(cfg["meta_sha256"] == digest, f"meta mismatch: {run}")
        versions.add(tuple(cfg[k] for k in (
            "source_sha256", "weights_manifest_sha256", "runner_sha256",
            "environment_sha256", "meta_sha256",
        )))
        for path in (run / "console.log", run / "gpu.csv", run / "time.txt"):
            check(path.is_file() and path.stat().st_size > 0, f"Missing resource log: {path}")
        raw = read(artifacts / "metrics.json")
        norm = read(run / "metrics_aupr.json")
        check(set(norm) == set(REFERENCE_PCT) and
              {k.replace("-AP", "-AUPR"): v for k, v in raw.items()} == norm,
              f"Mismatch of raw vs AUPR-named metrics: {run}")
        refs = read(run / "references.json")["paths"]
        train = meta["train"][cls]
        rng = torch.Generator(device="cpu").manual_seed(seed)
        draw = torch.randint(0, len(train), (shot,), generator=rng).tolist()
        expected = [train[i]["img_path"] for i in draw]
        check(refs == expected, f"Actual reference list differs from author sampling: {run}")
        if len(set(refs)) != len(refs):
            draws_with_duplicates.append({"category": cls, "shot": shot, "seed": seed})
        files = {n[:-4]: artifacts / n for n in PREDICTIONS}
        arrays = {k: np.load(v, mmap_mode="r", allow_pickle=False) for k, v in files.items()}
        total_bytes += sum(p.stat().st_size for p in files.values())
        rows = meta["test"][cls]
        n = len(rows)
        paths = [str(data / row["img_path"]) for row in rows]
        labels = [row["anomaly"] for row in rows]
        check(arrays["query_paths"].tolist() == paths, f"Query path order differs: {run}")
        check(arrays["gt_anomalys"].tolist() == labels, f"Image labels differ: {run}")
        check(arrays["gt_masks"].shape == arrays["pr_masks"].shape == (n, 518, 518),
              f"Pixel export dimensions differ: {run}")
        check(arrays["pr_anomalys"].shape == (n,), f"Image prediction dimensions differ: {run}")
        check(np.isfinite(arrays["pr_anomalys"]).all() and np.isfinite(arrays["pr_masks"]).all(),
              f"Non-finite predictions: {run}")
    check(len(versions) == 1, "Code, environment or dataset versions differ between runs")
    return {"completed_groups": len(checks), "meta_sha256": digest,
            "run_versions": dict(zip(
                ("source_version", "weights_manifest", "runner", "environment", "meta"),
                next(iter(versions)))),
            "draws_with_duplicate_prompts": draws_with_duplicates,
            "prediction_file_bytes": total_bytes}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    args = ap.parse_args()
    result = audit(args.results.resolve(), args.data.resolve())
    report = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    with args.report.open("x", encoding="utf-8") as f:
        f.write(report)
    print(report, end="")


if __name__ == "__main__":
    main()
