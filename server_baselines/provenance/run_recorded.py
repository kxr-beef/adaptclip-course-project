"""Record each unmodified AdaptCLIP run and gate batches on screw 0-shot."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone


REFERENCE_PCT = {
    "I-AUROC": 85.8578,
    "I-AUPR": 93.8389,
    "P-AUROC": 97.8954,
    "P-AUPR": 28.7522,
}
TOLERANCE_PP = 0.10
METRIC_NAMES = {"I-AP": "I-AUPR", "P-AP": "P-AUPR"}
SEEDS = (10, 20, 30)
PREDICTIONS = [
    "gt_masks.npy", "pr_masks.npy", "gt_anomalys.npy",
    "pr_anomalys.npy", "query_paths.npy",
]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_bundle(project):
    root = project.parent
    sources = root / "source_sha256.txt"
    for line in sources.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(project) or sha(path) != expected:
            raise RuntimeError(f"Source checksum mismatch: {relative}")
    weights = root / "weights_sha256.json"
    for filename, expected in json.loads(weights.read_text(encoding="utf-8")).items():
        path = (project / "local_weights" / filename).resolve()
        if path.parent != project / "local_weights" or sha(path) != expected:
            raise RuntimeError(f"Weight checksum mismatch: {filename}")
    return sha(sources), sha(weights)


def json_write(path, obj):
    with path.with_suffix(".tmp").open("w", encoding="utf-8") as out:
        json.dump(obj, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    path.with_suffix(".tmp").replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def acceptance(artifacts, metrics):
    import numpy as np

    arrays = {name[:-4]: np.load(artifacts / name, mmap_mode="r",
                                allow_pickle=False) for name in PREDICTIONS}
    labels = arrays["gt_anomalys"]
    paths = arrays["query_paths"]
    counts = {"total": int(labels.size), "normal": int((labels == 0).sum()),
              "anomalous": int((labels == 1).sum())}
    data_ok = (
        counts == {"total": 160, "normal": 41, "anomalous": 119}
        and labels.shape == (160,)
        and paths.shape == (160,)
        and len(set(paths.tolist())) == 160
        and arrays["pr_anomalys"].shape == (160,)
        and arrays["pr_masks"].shape == arrays["gt_masks"].shape == (160, 518, 518)
        and bool(np.isfinite(arrays["pr_anomalys"]).all())
        and bool(np.isfinite(arrays["pr_masks"]).all())
    )
    comparison = {}
    for name, ref in REFERENCE_PCT.items():
        actual = metrics[name] * 100
        comparison[name] = {"actual_percent": actual, "reference_percent": ref,
                            "delta_percentage_points": actual - ref,
                            "within_tolerance": abs(actual - ref) <= TOLERANCE_PP}
    return {"counts": counts, "data_ok": data_ok, "tolerance_pp": TOLERANCE_PP,
            "metrics": comparison, "passed": data_ok and all(
                row["within_tolerance"] for row in comparison.values())}


def sample_gpu(writer, f, gpu):
    """Sample total physical-GPU usage, not a per-process peak."""
    try:
        p = subprocess.run(
            ["nvidia-smi", "-i", gpu,
             "--query-gpu=uuid,memory.used,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"],
            timeout=4, capture_output=True, text=True,
        )
        if p.returncode == 0:
            fields = next(csv.reader([p.stdout.strip()], skipinitialspace=True))
            if len(fields) == 4:
                writer.writerow([now(), *fields, ""])
                f.flush()
                return int(fields[1])
        detail = f"nvidia-smi exit {p.returncode}"
    except (OSError, subprocess.TimeoutExpired, ValueError, StopIteration) as e:
        detail = str(e)
    writer.writerow([now(), "", "", "", "", detail])
    f.flush()
    return None


def run(project, output, common, gpu, data, batch_size, category, shot, seed,
        is_acceptance):
    key = dict(common, category=category, shot=shot, seed=seed,
               batch_size=batch_size, gpu_selector=gpu)
    run_dir = output / category / f"shot_{shot}" / f"seed_{seed}"
    marker = run_dir / "SUCCESS"
    artifacts = run_dir / "official"
    if marker.is_file():
        prior = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        if any(prior.get(k) != v for k, v in key.items()) or not all(
            (artifacts / n).is_file() for n in ["SUCCESS", "metrics.json", *PREDICTIONS]
        ) or not all((run_dir / n).is_file() for n in [
            "metrics_aupr.json", "references.json", "resource.json",
            "console.log", "gpu.csv", "time.txt",
        ]) or (is_acceptance and not json.loads(
            (run_dir / "acceptance.json").read_text(encoding="utf-8")
        ).get("passed")):
            raise RuntimeError(f"Existing SUCCESS does not match configuration/files: {run_dir}")
        print(f"Skip completed: {run_dir}", flush=True)
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()):
        raise RuntimeError(f"Partial run preserved. Use a fresh output root: {run_dir}")
    cmd = [
        sys.executable, "server_baseline.py", "--data", str(data), "--output",
        str(artifacts), "--category", category, "--shot", str(shot),
        "--seed", str(seed), "--batch-size", str(batch_size),
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1")
    prefix = ["/usr/bin/time", "-v", "-o", str(run_dir / "time.txt")]
    started = time.monotonic()
    json_write(run_dir / "run.json", dict(
        key, started_utc=now(), command=shlex.join(prefix + cmd),
        cwd=str(project), environment_overrides={
            "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1",
        }, fixed_settings={
            "image_size": 518, "feature_layers": [6, 12, 18, 24],
            "DPAM_layer": 20, "pq_context": True, "sigma": 4,
        },
    ))
    process = None
    exit_code = None
    peak = None
    before = None
    try:
        with (run_dir / "console.log").open("wb") as log, (
            run_dir / "gpu.csv"
        ).open("w", encoding="utf-8", newline="") as monitor:
            writer = csv.writer(monitor)
            writer.writerow(["timestamp_utc", "physical_uuid", "device_used_MiB",
                             "device_free_MiB", "utilization_pct", "error"])
            before = sample_gpu(writer, monitor, gpu)
            peak = before
            print(f"Start: {run_dir}", flush=True)
            process = subprocess.Popen(prefix + cmd, cwd=project, env=env,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            while process.poll() is None:
                used = sample_gpu(writer, monitor, gpu)
                if used is not None:
                    peak = max(peak if peak is not None else used, used)
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            exit_code = process.returncode
    finally:
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            except ProcessLookupError:
                pass
            exit_code = process.returncode
        json_write(run_dir / "resource.json", {
            "finished_utc": now(), "elapsed_seconds": round(time.monotonic() - started, 3),
            "exit_code": exit_code, "gpu_device_before_MiB": before,
            "gpu_device_sampled_peak_MiB": peak, "gpu_sample_period_seconds": 2,
            "cpu_peak_rss_and_timing": "time.txt",
            "note": "GPU memory is physical-device usage sampled, not per-process memory.",
        })
    if exit_code != 0 or not (artifacts / "SUCCESS").is_file():
        raise RuntimeError(f"Official inference failed ({exit_code}): {run_dir / 'console.log'}")
    if not all((artifacts / n).is_file() for n in PREDICTIONS):
        raise RuntimeError(f"Missing prediction exports: {artifacts}")
    raw = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    metrics = {METRIC_NAMES.get(k, k): float(v) for k, v in raw.items()}
    if set(metrics) != set(REFERENCE_PCT) or not all(
        math.isfinite(v) and 0 <= v <= 1 for v in metrics.values()
    ):
        raise RuntimeError(f"Unexpected metric exports: {artifacts}")
    json_write(run_dir / "metrics_aupr.json", metrics)
    paths = []
    if shot:
        prompt_list = artifacts / f"mvtec_{seed}seed_{shot}shot_test_prompts.txt"
        paths = prompt_list.read_text(encoding="utf-8").splitlines()
        if len(paths) != shot or any(not p.strip() for p in paths):
            raise RuntimeError(f"Wrong number of reference images: {prompt_list}")
    json_write(run_dir / "references.json", {"paths": paths, "with_replacement": True})
    if is_acceptance:
        check = acceptance(artifacts, metrics)
        json_write(run_dir / "acceptance.json", check)
        if not check["passed"]:
            raise RuntimeError(f"Acceptance did not pass: {run_dir / 'acceptance.json'}")
    temp_marker = run_dir / "SUCCESS.tmp"
    temp_marker.write_text("inference, exports, and recording completed\n", encoding="utf-8")
    temp_marker.replace(marker)
    print(f"Complete: {run_dir}", flush=True)


def matrix(phase):
    if phase == "acceptance":
        return [("screw", 0, 10)]
    categories = ("screw",) if phase == "screw-few" else ("bottle", "grid")
    shots = (1, 2, 4) if phase == "screw-few" else (0, 1, 2, 4)
    return [(category, shot, seed) for category in categories for shot in shots
            for seed in ((10,) if shot == 0 else SEEDS)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["acceptance", "screw-few", "expansion"])
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--env-record", required=True, type=Path)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--acceptance-run", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    project, data = args.project.resolve(), args.data.resolve()
    runner = Path(__file__).resolve()
    source_version, weights_version = check_bundle(project)
    env_record = args.env_record.resolve()
    actual_env = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze", "--all"],
        cwd=project, env=dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK="1"),
    )
    if actual_env != env_record.read_bytes():
        parser.error(f"live Python environment does not match {env_record}")
    common = {
        "source_sha256": source_version,
        "weights_manifest_sha256": weights_version,
        "runner_sha256": sha(runner),
        "meta_sha256": sha(data / "meta.json"),
        "environment_sha256": sha(env_record),
        "environment_record": str(env_record),
        "data_root": str(data),
    }
    if args.phase != "acceptance":
        if args.acceptance_run is None or not (args.acceptance_run / "SUCCESS").is_file():
            parser.error("a completed --acceptance-run is required before batches")
        rec = json.loads((args.acceptance_run / "run.json").read_text(encoding="utf-8"))
        if any(rec.get(k) != v for k, v in common.items()) or not json.loads(
            (args.acceptance_run / "acceptance.json").read_text(encoding="utf-8")
        ).get("passed"):
            parser.error("acceptance failed or code, environment, or data no longer matches")
    if args.phase == "expansion":
        for category, shot, seed in matrix("screw-few"):
            screw = args.results.resolve() / category / f"shot_{shot}" / f"seed_{seed}"
            if not (screw / "SUCCESS").is_file():
                parser.error(f"finish screw few-shot first: {screw}")
    for category, shot, seed in matrix(args.phase):
        run(project, args.results.resolve(), common, args.gpu, data, args.batch_size,
            category, shot, seed, args.phase == "acceptance")


if __name__ == "__main__":
    main()
