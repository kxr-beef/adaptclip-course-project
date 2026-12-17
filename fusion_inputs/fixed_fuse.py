"""Linear blend of original 0-shot and original k-shot final scores and maps."""
import argparse
import math
from pathlib import Path

import numpy as np

from plan import baseline_dir, read, save, sha


NAMES = ("pr_anomalys", "pr_masks", "query_paths")


def load(folder):
    return {k: np.load(folder / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in NAMES}


def equal_bits(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape and
            np.array_equal(a.view(np.uint8), b.view(np.uint8)))


def validate_pair(zero, few):
    paths = zero["query_paths"]
    if paths.ndim != 1 or len(set(paths.tolist())) != len(paths):
        raise ValueError("Expected a unique, one-dimensional query list")
    if not np.array_equal(paths, few["query_paths"]):
        raise ValueError("Query order differs across endpoints")
    for k, shape in (("pr_anomalys", (len(paths),)), ("pr_masks", (len(paths), 518, 518))):
        for x in (zero[k],few[k]):
            if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError(f"Invalid {k} for expected shape {shape}")


def linear(zero, few, alpha):
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Weight must be finite and in [0,1]")
    if alpha == 0:
        return zero
    if alpha == 1:
        return few
    return (np.float32(1-alpha) * zero + np.float32(alpha) * few).astype(np.float32,copy=False)


def blend(zero, few, image_alpha, pixel_alpha):
    return {"pr_anomalys": linear(zero["pr_anomalys"], few["pr_anomalys"], image_alpha),
            "pr_masks": linear(zero["pr_masks"], few["pr_masks"], pixel_alpha),
            "query_paths":zero["query_paths"]}


def endpoint_check(zero, few):
    result = {}
    for weight, expected in ((0,zero),(1,few)):
        result[str(weight)] = {k: equal_bits(v, expected[k])
            for k,v in blend(zero, few, weight, weight).items()}
    if not all(ok for d in result.values() for ok in d.values()):
        raise ValueError("Fixed fusion endpoint mismatch")
    return result


def source_pair(baseline, cls, shot, seed, plan):
    if shot not in (2,4):
        raise ValueError("Expected an original 2- or 4-shot run")
    group = next(g for g in plan["groups"]
                 if (g["category"],g["shot"],g["seed"]) == (cls,shot,seed))
    zero_path = baseline_dir(baseline, cls, 0, 10)
    few_path = baseline_dir(baseline, cls, shot, seed)
    for root, s, r in ((zero_path, 0, 10),(few_path, shot, seed)):
        if not (root/"SUCCESS").is_file() or not (root/"official/SUCCESS").is_file():
            raise ValueError(f"Not a completed original baseline: {root}")
        cfg=read(root/"run.json")
        if (cfg["category"], cfg["shot"], cfg["seed"], cfg["meta_sha256"]) != (
                cls,s,r,plan["meta_sha256"]):
            raise ValueError(f"Original endpoint config mismatch: {root}")
        if any(cfg[k] != v for k,v in plan["inference_versions"].items()):
            raise ValueError(f"Original endpoint version mismatch: {root}")
    if read(few_path/"references.json")["paths"] != group["baseline_reference_paths"]:
        raise ValueError("k-shot endpoint reference list changed")
    zero,few=load(zero_path/"official"),load(few_path/"official")
    validate_pair(zero,few)
    return zero,few,zero_path,few_path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",required=True,type=Path)
    p.add_argument("--plan",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--endpoint-audit",action="store_true",
                   help="Test 0 and 1 for all 18 groups without producing arrays or metrics.")
    p.add_argument("--category")
    p.add_argument("--shot",type=int)
    p.add_argument("--seed",type=int)
    p.add_argument("--weight",type=float)
    p.add_argument("--pixel-weight",type=float,help="Defaults to --weight")
    a=p.parse_args()
    plan=read(a.plan)
    baseline=a.baseline.resolve(strict=True)
    out=a.out.resolve()
    if out.is_relative_to(baseline):
        p.error("Output must be outside original baseline directory")
    if a.endpoint_audit:
        report=[]
        for g in plan["groups"]:
            cls,s,seed=(g[k] for k in ("category","shot","seed"))
            z,k,zp,kp=source_pair(baseline,cls,s,seed,plan)
            report.append({"category":cls,"shot":s,"seed":seed,"zero_source":str(zp/"official"),
                           "few_source":str(kp/"official"),"bitwise_equal":endpoint_check(z,k)})
        save(out,{"passed":True,"endpoint_groups":len(report),"groups":report,
                  "plan_sha256":sha(a.plan),"code_sha256":sha(Path(__file__)),
                  "no_target_labels_accessed":True,"interior_weights_evaluated":False})
        return
    if None in (a.category,a.shot,a.seed,a.weight):
        p.error("Provide category, shot, seed and weight for a materialized blend")
    z,k,zp,kp=source_pair(baseline,a.category,a.shot,a.seed,plan)
    pixel_weight=a.weight if a.pixel_weight is None else a.pixel_weight
    arrays=blend(z,k,a.weight,pixel_weight)
    out.mkdir(parents=True,exist_ok=False)
    for key,arr in arrays.items():
        np.save(out/f"{key}.npy",arr,allow_pickle=False)
    saved=load(out)
    for name, expected in arrays.items():
        if not equal_bits(saved[name],expected):
            raise IOError(f"Serialized prediction mismatch: {name}")
    save(out/"fusion.json",{"image_weight":a.weight,"pixel_weight":pixel_weight,
                           "zero_source":str(zp/"official"),"few_source":str(kp/"official"),
                           "plan_sha256":sha(a.plan),"code_sha256":sha(Path(__file__)),
                           "arrays":{key:{"shape":list(arr.shape),"sha256":sha(out/f"{key}.npy")}
                                     for key,arr in saved.items()},
                           "no_target_labels_accessed":True})
    (out/"SUCCESS").touch()


if __name__=="__main__":
    main()
