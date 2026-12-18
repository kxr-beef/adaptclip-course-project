"""Extract only the requested cases, with one heatmap scale for all panels."""
import argparse
from pathlib import Path, PurePosixPath
import re
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image

from export_inputs import CLASS_COUNTS, array, csvfile, key, make_queries, path_checked
from export_inputs import read, read_csv, receipt, require, sha, write_json


def inside(root, rel):
    p=PurePosixPath(rel)
    require(not p.is_absolute() and ".." not in p.parts and "\\" not in rel, "Invalid relative path")
    path=(root/p.as_posix()).resolve(strict=True)
    require(path.is_relative_to(root) and path.is_file(), "Path outside dataset")
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("server","requests","out"):
        parser.add_argument("--"+n,type=Path,required=True)
    parser.add_argument("--source-main",required=True)
    a=parser.parse_args()
    require(re.fullmatch(r"[0-9a-f]{40}",a.source_main), "Provide full source main commit")
    server=a.server.resolve(strict=True)
    out=a.out.resolve()
    data=server/"data/mvtec"
    require(out.is_relative_to(server/"diagnosis-stage"),"Use private diagnosis-stage directory")
    meta_path=data/"meta.json"
    meta=read(meta_path)
    mh=sha(meta_path)
    requests=read_csv(a.requests)
    require(len(requests)==14 and len({(*key(r),r["query_id"]) for r in requests})==14,
            "Unexpected or duplicate B case cohort")
    sources,found,cases={},[],[]
    for r in requests:
        c,shot,seed=key(r)
        require(c in CLASS_COUNTS and (shot,seed)==(4,10),"Unexpected case run")
        if c not in sources:
            rows,expected,labels=make_queries(data,meta,c)
            group_data=[]
            for s in (0,4):
                run=server/"results/v1"/c/f"shot_{s}"/"seed_10"
                official=run/"official"
                cfg=read(run/"run.json")
                require((run/"SUCCESS").is_file() and (official/"SUCCESS").is_file()
                        and (cfg["category"],cfg["shot"],cfg["seed"],cfg["meta_sha256"])==
                        (c,s,10,mh),"Invalid source run")
                paths={k:official/f"{k}.npy" for k in ("query_paths","gt_anomalys","pr_anomalys","pr_masks")}
                path_checked(paths["query_paths"],expected)
                require(np.array_equal(array(paths["gt_anomalys"]),labels),"Label mismatch")
                scores,maps=array(paths["pr_anomalys"]),array(paths["pr_masks"])
                require(scores.shape==(len(rows),) and maps.shape==(len(rows),518,518)
                        and maps.dtype==np.float32, "Wrong array dimensions")
                group_data.append((scores,maps,{k:receipt(p) for k,p in paths.items()} |
                    {"run":receipt(run/"run.json"),"references":receipt(run/"references.json"),
                     "versions":{field:cfg[field] for field in ("source_sha256","runner_sha256",
                         "weights_manifest_sha256","environment_sha256","meta_sha256")}}))
            sources[c]=({q["query_id"]:(i,q) for i,q in enumerate(rows)},group_data)
        ids,groups=sources[c]
        i,q=ids[r["query_id"]]
        require(q["query_relative_path"]==r["query_relative_path"] and q["label"]==int(r["label"]),
                "B and baseline refer to different query")
        z,k=groups
        require(float(z[0][i])==float(r["zero_score_01"]) and float(k[0][i])==float(r["few_score_01"]),
                "B score no longer matches baseline")
        pair=[np.array(g[1][i]) for g in groups]
        require(all(np.isfinite(m).all() and 0<=m.min()<=m.max()<=1 for m in pair),"Invalid heatmap")
        found.append((r,i,q,pair))
    vmax=max(float(m.max()) for _,_,_,pair in found for m in pair)
    require(vmax>0,"No nonzero pixel in B cases")
    shared_scale=Normalize(vmin=0,vmax=vmax,clip=False)
    out.mkdir(parents=True,exist_ok=False,mode=0o700)
    audited=[]
    for r,i,q,(z,k) in found:
        c,shot,seed=key(r)
        qid=r["query_id"]
        folder=out/qid
        folder.mkdir()
        original=inside(data,q["query_relative_path"])
        # Native-resolution input image and native mask (all-zero PNG for normals).
        rel=meta["test"][c][i]["mask_path"]
        source_mask=inside(data,rel) if rel else None
        require(bool(source_mask)==bool(q["label"]),"Missing or unexpected native defect mask")
        copied=folder/("original"+original.suffix)
        shutil.copyfile(original,copied)
        mask_path=folder/"mask.png"
        with Image.open(original) as im:
            rgb=im.convert("RGB")
        if source_mask:
            with Image.open(source_mask) as im:
                require(im.size==rgb.size,"Native mask size mismatch")
                mask=im.convert("L")
        else:
            mask=Image.new("L",rgb.size,0)
        mask.save(mask_path)
        np.save(folder/"zero_heatmap.npy",z,allow_pickle=False)
        np.save(folder/"few_heatmap.npy",k,allow_pickle=False)
        fig,axs=plt.subplots(1,4,figsize=(13,3.6),layout="constrained")
        axs[0].imshow(rgb); axs[0].set_title("Input")
        axs[1].imshow(mask,cmap="gray",vmin=0,vmax=255); axs[1].set_title("Native mask")
        heat=axs[2].imshow(z,cmap="magma",norm=shared_scale); axs[2].set_title("Zero-shot")
        axs[3].imshow(k,cmap="magma",norm=shared_scale); axs[3].set_title("4-shot / seed 10")
        for axis in axs:
            axis.set_axis_off()
        fig.colorbar(heat,ax=axs[2:],shrink=.68,label="Saved anomaly score")
        fig.suptitle(qid)
        fig.savefig(folder/"comparison.png",dpi=150)
        plt.close(fig)
        source= sources[c][1]
        # Verify every materialized artifact against its corresponding source row.
        require(sha(copied)==sha(original),"Copied input is not byte-identical")
        with Image.open(copied) as im:
            require(im.size==rgb.size,"Output image has wrong dimensions")
            im.verify()
        with Image.open(mask_path) as im:
            im.load()
            actual=np.asarray(im)
            require(im.size==rgb.size and im.mode=="L" and np.array_equal(actual,np.asarray(mask)),
                    "Saved mask differs from native labels or native dimensions")
            require(bool(actual.any())==bool(q["label"]),"Normal mask is not all-zero or defect mask is empty")
        for name, expected_map, group in (("zero",z,source[0]),("few",k,source[1])):
            saved=array(folder/f"{name}_heatmap.npy")
            require(saved.shape==(518,518) and saved.dtype==np.float32 and
                    np.array_equal(saved,expected_map) and np.array_equal(saved,group[1][i]),
                    f"Saved {name} heatmap does not equal the identified baseline row")
        with Image.open(folder/"comparison.png") as im:
            preview_size=im.size
            require(preview_size==(1950,540),"Wrong preview dimensions")
            im.verify()
        outputs={"original":copied,"mask":mask_path,"zero_heatmap":folder/"zero_heatmap.npy",
                 "few_heatmap":folder/"few_heatmap.npy","comparison":folder/"comparison.png"}
        require(set(folder.iterdir())==set(outputs.values()), "Wrong per-case file inventory")
        audited.append({"query_id":qid,"original_size_wh":list(rgb.size),"mask_size_wh":list(rgb.size),
                        "nonzero_mask_pixels":int(np.count_nonzero(actual)),
                        "both_heatmaps_shape":[518,518],"both_heatmaps_dtype":"float32",
                        "both_heatmaps_equal_source_row":True,"preview_size_wh":list(preview_size),
                        "files":{name:receipt(path) for name,path in outputs.items()}})
        cases.append({"category":c,"shot":shot,"seed":seed,"query_id":qid,
            "query_relative_path":q["query_relative_path"],"query_index_0based":i,"label":q["label"],
            "reason":r["reason"],"zero_score_01":r["zero_score_01"],"few_score_01":r["few_score_01"],
            "mean_delta_pp":r["mean_delta_pp"],"reference_sd_01":r["ref_sd_01"],
            "native_mask_relative_path":rel,"mask_origin":"native" if source_mask else "generated_all_zero",
            "source_image_sha256":sha(original),"source_mask_sha256":sha(source_mask) if source_mask else "",
            "zero_min":float(z.min()),"zero_max":float(z.max()),"few_min":float(k.min()),"few_max":float(k.max()),
            "map_colormap":"magma","map_display_min":0,"map_display_max":vmax,
            "server_original":str(copied),"server_mask":str(mask_path),
            "server_zero_array":str(folder/"zero_heatmap.npy"),"server_few_array":str(folder/"few_heatmap.npy"),
            "server_comparison":str(folder/"comparison.png"),
            "baseline_zero_array_sha256":source[0][2]["pr_masks"]["sha256"],
            "baseline_few_array_sha256":source[1][2]["pr_masks"]["sha256"],
            "baseline_zero_run":str(Path(source[0][2]["run"]["path"]).parent),
            "baseline_few_run":str(Path(source[1][2]["run"]["path"]).parent),
            "source_main_commit":a.source_main,"meta_sha256":mh,
            "zero_inference_source_sha256":source[0][2]["versions"]["source_sha256"],
            "few_inference_source_sha256":source[1][2]["versions"]["source_sha256"],
            "image_width":rgb.width,"image_height":rgb.height,"heatmap_width":518,"heatmap_height":518,
            "private_bundle":str(out.with_suffix(".tar.gz")),
            "private_bundle_subdirectory":f"{out.name}/{qid}"})
    expected_ids=[r["query_id"] for r in requests]
    require([r["query_id"] for r in cases]==expected_ids and
            {f.name for f in out.iterdir()}==set(expected_ids),"Missing or extra case directory")
    target=out/"manifest.csv"
    csvfile(target,cases)
    require(read_csv(target)==[{k:str(v) for k,v in r.items()} for r in cases],"CSV round-trip changed")
    write_json(out/"checks.json",{"passed":True,"case_count":len(cases),"source_main_commit":a.source_main,
        "command_argv":[sys.executable,*sys.argv],
        "exporter":receipt(Path(__file__)),"requests":receipt(a.requests),"data_meta":receipt(meta_path),
        "versions":{"python":sys.version.split()[0],"numpy":np.__version__,
                    "pillow":Image.__version__,"matplotlib":matplotlib.__version__},
        "baseline_sources":{c:{str(s):row[2] for s,row in zip((0,4),v[1])} for c,v in sources.items()},
        "query_ids_scores_labels_and_order_verified":True,"target_inference_performed":False,
        "counts":{"originals":len(cases),"masks":len(cases),"heatmap_arrays":2*len(cases),
                  "previews":len(cases),"all_zero_normal_masks":sum(r["label"]==0 for r in cases),
                  "nonempty_defect_masks":sum(r["label"]==1 for r in cases)},
        "read_after_write_verified":True,"per_case_assets":audited,
        "color_scale":{"vmin":0,"vmax":vmax,"cmap":"magma","normalization":"one shared linear scale for all panels"},
        "manifest":receipt(target),"assets":"Not published; restricted to the team."})
    print(f"{len(cases)} cases saved on server; common display scale 0 to {vmax}",flush=True)


if __name__=="__main__":
    main()
