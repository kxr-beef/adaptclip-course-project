"""Label-free score and reference-disagreement summaries of saved predictions."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from fixed_fuse import load, source_pair
from plan import read, save


PROBS = (0.01, 0.05, 0.5, 0.95, 0.99)
BIN_COUNT = 4096


def describe(values):
    q = np.quantile(values, PROBS)
    return dict(min=float(np.min(values)), max=float(np.max(values)),
                mean=float(np.mean(values,dtype=np.float64)), sd=float(np.std(values,dtype=np.float64)),
                **{f"p{int(p*100):02d}":float(a) for p,a in zip(PROBS,q)})


def map_summary(maps):
    hist = np.zeros(BIN_COUNT,dtype=np.int64)
    n = total = squares = 0
    lo, hi = 1, 0
    for image in maps:
        x = image.ravel().astype(np.float64)
        if not np.isfinite(x).all() or np.min(x)<0 or np.max(x)>1:
            raise ValueError("Invalid heatmap")
        lo,hi=min(lo,float(x.min())),max(hi,float(x.max()))
        n += x.size
        total += x.sum()
        squares += np.dot(x,x)
        counts,_=np.histogram(x, bins=BIN_COUNT, range=(0,1))
        hist+=counts
    if int(hist.sum())!=n:
        raise ValueError("Histogram lost pixel entries")
    cum=hist.cumsum()
    return dict(min=lo,max=hi,mean=float(total/n),
                sd=float(np.sqrt(max(0,squares/n-(total/n)**2))),
                **{f"p{int(p*100):02d}":float((np.searchsorted(cum,p*n)+0.5)/BIN_COUNT)
                   for p in PROBS})


def disagreement(a,b):
    x,y=a["pr_anomalys"],b["pr_anomalys"]
    diff=np.abs(x.astype(np.float64)-y)
    v=np.empty(len(x))
    for i, (m,n) in enumerate(zip(a["pr_masks"],b["pr_masks"])):
        v[i]=np.mean(np.abs(m.astype(np.float64)-n))
    return {"image_score_mae":float(diff.mean()),"image_score_max_abs":float(diff.max()),
            "heatmap_pixel_mae":float(v.mean()),"heatmap_query_mae_p95":float(np.quantile(v,0.95)),
            "heatmap_query_mae_max":float(v.max())}


def write_csv(path,rows):
    with path.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("baseline","stage","out"):
        p.add_argument("--"+key,required=True,type=Path)
    a=p.parse_args()
    stage=a.stage.resolve(strict=True)
    plan=read(stage/"records/reference_plan.json")
    baseline=a.baseline.resolve(strict=True)
    manifest, pair_cache, used = {}, {}, {}
    dist,pairs,groups=[],[],[]
    for g in plan["groups"]:
        c,shot,seed=(g[k] for k in ("category","shot","seed"))
        zero,few,zp,kp=source_pair(baseline,c,shot,seed,plan)
        # Zero only needs one descriptor per category, not one per group.
        for source,identity,pred in (("zero",f"{c}_0shot_seed10",zero),
                                     ("original_few", f"{c}_{shot}shot_seed{seed}",few)):
            if identity not in used:
                used[identity]=1
                dist.extend(descriptors(c,source,identity,pred))
        refs=list(dict.fromkeys(g["reference_ids"]))
        values={}
        multiplicity={ref:g["reference_ids"].count(ref) for ref in refs}
        for ref in refs:
            if ref not in manifest:
                folder=stage/"single"/ref
                if not (folder/"SUCCESS").is_file():
                    raise ValueError(f"Single reference missing: {ref}")
                manifest[ref]=pmeta=read(folder/"prediction.json")
                if pmeta["reference"]["id"]!=ref or pmeta["meta_sha256"]!=plan["meta_sha256"]:
                    raise ValueError(f"Wrong reference evidence: {ref}")
            rec=manifest[ref]
            folder=Path(rec["files"]["pr_masks"]["path"]).parent
            val=load(folder)
            if not np.array_equal(val["query_paths"],zero["query_paths"]):
                raise ValueError(f"Single reference query order mismatch: {ref}")
            values[ref]=val
            if ref not in used:
                used[ref]=1
                dist.extend(descriptors(c,"single",ref,val))
        actual=[]
        for r,s in combinations(refs,2):
            k=tuple(sorted((r,s)))
            if k not in pair_cache:
                pair_cache[k]=disagreement(values[r],values[s])
            actual.append(pair_cache[k])
            pairs.append({"category":c,"shot":shot,"seed":seed,"ref_a":r,"ref_b":s,
                          **pair_cache[k]})
        groups.append({"category":c,"shot":shot,"seed":seed,"slot_count":shot,
                       "unique_refs":len(refs),"pair_count":len(actual),
                       "repeat_slots":shot-len(refs),
                       "ordering":g["reference_ids"],"multiplicity":multiplicity,
                       **{f"mean_pair_{k}":float(np.mean([r[k] for r in actual]))
                          if actual else None for k in ("image_score_mae","heatmap_pixel_mae")}})
    a.out.mkdir(parents=True,exist_ok=False)
    write_csv(a.out/"score_distributions.csv",dist)
    write_csv(a.out/"pairwise_reference_disagreement.csv",pairs)
    save(a.out/"group_reference_disagreement.json",groups)
    save(a.out/"prediction_manifest.json",manifest)
    save(a.out/"distribution_method.json",{
        "image_and_per_query_heatmap_max_quantiles":"exact NumPy linear quantiles",
        "pooled_pixel_quantiles":"midpoints of cumulative histogram bins on [0,1]",
        "histogram_bins":BIN_COUNT,"pooled_pixel_bin_width":1/BIN_COUNT,
        "sd":"population SD of descriptive scores, not the baseline across-seed metric SD",
        "pairs":"distinct reference IDs; repeated slots preserved in groups, no artificial self-pairs",
        "target_labels_used":False,"calibrator_fitted":False})


def descriptors(c,source,ident,pred):
    return [{"category":c,"source":source,"prediction_id":ident,"scale":scale,**stats}
            for scale,stats in (
                ("image_score",describe(pred["pr_anomalys"])),
                ("pooled_heatmap",map_summary(pred["pr_masks"])),
                ("query_heatmap_max",describe(pred["pr_masks"].max(axis=(1,2)))))]


if __name__=="__main__":
    main()
