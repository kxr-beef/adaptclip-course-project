"""Use the baseline's official 1-shot inference with an explicit reference."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from plan import CATEGORIES, baseline_dir, read, save, sha

NAMES = ("pr_anomalys", "pr_masks", "query_paths")


def expected_order(data, meta, category):
    return np.asarray([str(data / row["img_path"]) for row in meta["test"][category]])


def validate(predictions, expected):
    scores, maps, paths = (predictions[k] for k in NAMES)
    if not np.array_equal(paths, expected):
        raise ValueError("Prediction rows do not match test metadata order")
    info = {}
    for k, arr, shape in ((NAMES[0], scores, (len(expected),)),
                          (NAMES[1], maps, (len(expected), 518, 518))):
        if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError(f"{k}: invalid shape, dtype or values: {arr.shape}, {arr.dtype}")
        lo, hi = float(arr.min()), float(arr.max())
        if not (0 <= lo <= hi <= 1):
            raise ValueError(f"{k} outside [0,1]: {lo}, {hi}")
        info[k] = {"shape": list(shape), "dtype": str(arr.dtype), "min": lo, "max": hi}
    return info


def load(directory):
    return {k: np.load(directory / (k + ".npy"), mmap_mode="r", allow_pickle=False) for k in NAMES}


def fingerprint(paths):
    return {k: {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}
            for k, path in paths.items()}


def verify_environment(project, data, plan, baseline):
    if sha(data / "meta.json") != plan["meta_sha256"]:
        raise ValueError("meta does not match the baseline")
    manifest = project.parent / "source_sha256.txt"
    records = plan["inference_versions"]
    if sha(manifest) != records["source_sha256"]:
        raise ValueError("source version mismatch")
    for line in manifest.read_text().splitlines():
        sig, path = line.split("  ", 1)
        if sha(project.parent / path) != sig:
            raise ValueError(f"source differs: {path}")
    path = project.parent / "weights_sha256.json"
    if sha(path) != records["weights_manifest_sha256"]:
        raise ValueError("weight manifest mismatch")
    for filename, sig in read(path).items():
        if sha(project / "local_weights" / filename) != sig:
            raise ValueError(f"weight differs: {filename}")
    env = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], cwd=project)
    if hashlib.sha256(env).hexdigest() != records["environment_sha256"]:
        raise ValueError("installed inference environment mismatch")
    acceptance = read(baseline_dir(baseline, "screw", 0, 10) / "run.json")
    if any(acceptance["fixed_settings"][k] != v for k, v in plan["settings"].items()
           if k in acceptance["fixed_settings"]):
        raise ValueError("baseline fixed settings mismatch")
    if acceptance["batch_size"] != plan["settings"]["batch_size"]:
        raise ValueError("baseline batch size changed")


class CachedOneShot:
    """CPU RAM feature cache, bound to verified model, actual image tensor and call order."""
    def __init__(self, project, data, category, meta, expected):
        sys.path.insert(0, str(project))
        import test
        self.official = test
        self.orig = (test.adaptcliplib.load, test.Dataset, test.PromptDataset, test.Evaluator.run)
        self.project, self.data, self.category, self.meta = project, data, category, meta
        self.expected = expected
        self.cache = {}
        self.cache_bytes = 0
        self.encode_seconds = 0.0
        self.cache_hits = 0

    def infer(self, ref, out, seed):
        t = self.official
        old_load, old_dataset, old_prompt, old_eval = self.orig
        seen = []
        call = 0
        result = {}

        def class_dataset(*args, **kwargs):
            return old_dataset(*args, **(kwargs | {"class_name": self.category}))

        def prompt(*args, **kwargs):
            p = old_prompt(*args, **(kwargs | {"class_name": self.category, "k_shots": 0}))
            found = [row for row in self.meta["train"][self.category] if row["img_path"] == ref["image"]]
            if len(found) != 1 or found[0]["anomaly"]:
                raise ValueError(f"Not a unique normal training reference: {ref}")
            p.prompt_data_all = found
            p.k_shots, p.length = 1, 1
            seen.append(found[0]["img_path"])
            return p

        def model_loader(_name, *args, **kwargs):
            model, pre = old_load(str(self.project/"local_weights/ViT-L-14-336px.pt"), *args, **kwargs)
            original = model.encode_image

            def encode(image, *pos, **kw):
                nonlocal call
                index = call - 1
                call += 1
                if index == -1:   # Exactly one reference before queries.
                    return original(image, *pos, **kw)
                if image.shape != (1, 3, 518, 518) or index >= len(self.expected):
                    raise ValueError("Official call pattern changed")
                sig = hashlib.sha256(image.cpu().contiguous().numpy().tobytes()).hexdigest()
                if index not in self.cache:
                    start = time.monotonic()
                    feat, patches = original(image, *pos, **kw)
                    torch.cuda.synchronize()
                    self.encode_seconds += time.monotonic() - start
                    copies = [x.detach().cpu().contiguous().clone() for x in (feat, *patches)]
                    self.cache_bytes += sum(x.numel() * x.element_size() for x in copies)
                    self.cache[index] = (sig, copies)
                    return feat, patches
                existing_sig, copies = self.cache[index]
                if sig != existing_sig:
                    raise ValueError(f"Cache query tensor mismatch at row {index}")
                self.cache_hits += 1
                values = [x.to(image.device) for x in copies]
                return values[0], values[1:]
            model.encode_image = encode
            return model, pre

        def export(_evaluator, batch, cls, _logger=None):
            if cls != self.category or result:
                raise ValueError("Unexpected official evaluator call")
            for k in NAMES[:2]:
                result[k] = batch[k].detach().cpu().numpy()
            result[NAMES[2]] = batch[NAMES[2]].astype(str)
            return {}  # No target-label-based evaluation in this stage.

        t.adaptcliplib.load, t.Dataset, t.PromptDataset, t.Evaluator.run = (
            model_loader, class_dataset, prompt, export)
        try:
            # The stock logger keeps global handlers. Use one fresh logger per run.
            import logging
            base_handler = t.get_logger
            t.get_logger = lambda *a, **k: logging.getLogger("fusion." + ref["id"])
            t.setup_seed(seed)
            t.test(SimpleNamespace(
                image_size=518, features_list=[6, 12, 18, 24], test_data_path=str(self.data),
                save_path=str(out), dataset="mvtec", batch_size=1, k_shots=1, seed=seed,
                vl_reduction=4, pq_mid_dim=128, pq_context=True, n_ctx=12, eval_metrics=[],
                pretrained_model="ViT-L/14@336px", visual_learner=True, textual_learner=True,
                pq_learner=True, sigma=4, fusion_type="average_mean", class_name=self.category,
                checkpoint_path=str(self.project/"local_weights/epoch_15.pth"),
            ))
        finally:
            t.adaptcliplib.load, t.Dataset, t.PromptDataset, t.Evaluator.run = self.orig
            t.get_logger = base_handler
        if seen != [ref["image"]] or call != len(self.expected) + 1:
            raise ValueError("Reference/query call audit failed")
        validate(result, self.expected)
        return result


def existing(ref, baseline, records, expected):
    run = baseline_dir(baseline, ref["category"], 1, ref["reused_baseline_seed"])
    if not (run/"SUCCESS").is_file() or not (run/"official/SUCCESS").is_file():
        raise ValueError(f"Original 1-shot is incomplete: {run}")
    cfg = read(run/"run.json")
    for key in ("meta_sha256",):
        if cfg[key] != records[key]:
            raise ValueError(f"Reuse mismatch: {key}")
    for k, v in records["inference_versions"].items():
        if cfg[k] != v:
            raise ValueError(f"Reuse mismatch: {k}")
    if (cfg["category"], cfg["shot"], cfg["seed"], cfg["batch_size"]) != (
            ref["category"], 1, ref["reused_baseline_seed"], 1):
        raise ValueError("Original 1-shot config mismatch")
    if any(cfg["fixed_settings"][k] != v for k, v in records["settings"].items()
           if k in cfg["fixed_settings"]):
        raise ValueError("Original 1-shot settings mismatch")
    if read(run/"references.json")["paths"] != [ref["image"]]:
        raise ValueError("Original 1-shot reference mismatch")
    prompts = list((run/"official").glob("*_prompts.txt"))
    if len(prompts) != 1 or prompts[0].read_text().splitlines() != [ref["image"]]:
        raise ValueError("Original official prompt list mismatch")
    pred = load(run/"official")
    return run, pred, validate(pred, expected)


def run(a):
    project, baseline, data, out = [p.resolve(strict=True) for p in (a.project,a.baseline,a.data,a.out)]
    plan = read(a.plan)
    verify_environment(project, data, plan, baseline)
    meta = read(data/"meta.json")
    os.chdir(project)
    chosen = plan["pilot"]["reference_ids"] if a.phase == "pilot" else list(plan["references"])
    pilot_pass = out/"records/pilot_acceptance.json"
    if a.phase == "remaining" and not read(pilot_pass)["passed"]:
        raise ValueError("Pilot must pass before bulk launch")
    order_file = out/"query_order"
    order_file.mkdir(exist_ok=True)
    predictions = out/"single"
    predictions.mkdir(exist_ok=True)
    records = out/"records"
    started = time.monotonic()
    all_refs = []
    for category in CATEGORIES:
        refs = [plan["references"][k] for k in chosen if plan["references"][k]["category"] == category]
        if not refs:
            continue
        expected = expected_order(data, meta, category)
        if not np.array_equal(load(baseline_dir(baseline,category,0,10)/"official")["query_paths"],expected):
            raise ValueError("Zero-shot baseline query order mismatch")
        target = order_file / (category + ".json")
        if not target.exists():
            save(target, expected.tolist())
        if read(target) != expected.tolist():
            raise ValueError("Persisted ordered query list mismatch")
        engine = CachedOneShot(project,data,category,meta,expected)
        for ref in refs:
            dest = predictions/ref["id"]
            if (dest/"SUCCESS").is_file():
                record = read(dest/"prediction.json")
                if record["reference"] != ref or record["plan_sha256"] != sha(a.plan):
                    raise ValueError("Reference/plan mismatch when resuming")
                paths = {k: Path(record["files"][k]["path"]) for k in NAMES}
                if fingerprint(paths) != record["files"]:
                    raise ValueError("Saved prediction byte/hash mismatch")
                all_refs.append(record)
                continue
            dest.mkdir(exist_ok=False)
            begin = time.monotonic()
            hits = engine.cache_hits
            encode_before = engine.encode_seconds
            torch.cuda.reset_peak_memory_stats()
            reuse = ref["reused_baseline_seed"] is not None
            witness = None
            if reuse:
                orig, pred, info = existing(ref, baseline, plan, expected)
                location = orig/"official"
                if a.phase == "pilot":
                    rebuilt = engine.infer(ref,dest,ref["reused_baseline_seed"])
                    witness = {}
                    for k in NAMES[:2]:
                        difference = float(np.max(np.abs(rebuilt[k]-pred[k])))
                        witness[k] = {"bitwise_equal": np.array_equal(rebuilt[k],pred[k]),
                                      "max_abs_difference": difference}
                        if difference > 2e-6:
                            raise ValueError(f"137 equivalence failed for {k}: {difference}")
                    del rebuilt
            else:
                pred = engine.infer(ref,dest,10)
                info = validate(pred,expected)
                location = dest
                for k, array in pred.items():
                    np.save(dest/(k+".npy"),array,allow_pickle=False)
            hashes = fingerprint({k: location/(k+".npy") for k in NAMES})
            save(dest/"prediction.json", row := {
                "reference":ref, "plan_sha256":sha(a.plan), "baseline_version":plan["inference_versions"],
                "experiment_code_sha256":sha(Path(__file__)), "meta_sha256":plan["meta_sha256"],
                "settings":plan["settings"], "query_order":str(target), "query_order_sha256":sha(target),
                "inference_seed": (ref["reused_baseline_seed"] if reuse else 10),
                "provenance":"baseline_reuse_no_copy" if reuse else "explicit_single_reference",
                "reuse_witness":witness, "files": hashes, "validation": info,
                "elapsed_seconds": time.monotonic()-begin, "cache_hit_queries": engine.cache_hits-hits,
                "new_query_encode_seconds": engine.encode_seconds-encode_before,
                "cache_bytes_cpu_ram": engine.cache_bytes,
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
            })
            (dest/"SUCCESS").touch()
            all_refs.append(row)
            print(ref["id"], row["provenance"], "seconds", round(row["elapsed_seconds"],2),
                  "cache_hits", row["cache_hit_queries"], flush=True)
            del pred
            gc.collect()
            torch.cuda.empty_cache()
        del engine
        gc.collect()
    save(records/f"{a.phase}_predictions.json", all_refs)
    save(records/f"{a.phase}_acceptance.json", {
        "passed": True, "phase":a.phase, "chosen_references": chosen, "count":len(all_refs),
        "seconds":time.monotonic()-started, "model":torch.cuda.get_device_name(0),
        "cache_location":"process CPU RAM, one class at a time; released on completion, no disk cache",
        "predict_command": [sys.executable,*sys.argv], "project":str(project),
        "data":str(data),"baseline":str(baseline),"outputs":str(out),
        "new_selected_npy_bytes":sum(sum(f["bytes"] for f in r["files"].values())
            for r in all_refs if r["provenance"]=="explicit_single_reference"),
        "test_labels_used_for_selection":False})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["pilot","remaining"])
    for k in ("project","data","baseline","out","plan"):
        p.add_argument("--"+k,required=True,type=Path)
    a=p.parse_args()
    a.plan=a.plan.resolve(strict=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    run(a)
