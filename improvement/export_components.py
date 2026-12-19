"""Export frozen/replayed official image fusion inputs without implementing a new fusion."""
import argparse
import gc
import logging
import os
from pathlib import Path, PurePosixPath
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from export_inputs import array, csvfile, read, read_csv, receipt, require, sha, write_json
from diagnostic_components import instrument, verified_versions

DEV = ("screw", "bottle", "grid")
AUX = ("carpet", "capsule")
HELDOUT = ("leather", "metal_nut", "transistor")
SEEDS = (10, 20, 30)
TOL = 2e-6
NAMES = ("query_paths", "gt_anomalys", "gt_masks", "pr_anomalys", "pr_masks")
VERSIONS = ("source_sha256","runner_sha256","weights_manifest_sha256","environment_sha256","meta_sha256")
BASE_SETTINGS = dict(image_size=518, feature_layers=[6,12,18,24], DPAM_layer=20,
                     pq_context=True, batch_size=1, sigma=4, fusion_type="average_mean")


def key(row):
    return row["category"], int(row["shot"]), int(row["seed"])


def cohort(categories):
    return [(c,s,seed) for c in categories for s in (0,1,2,4)
            for seed in ((10,) if s==0 else SEEDS)]


def series(meta, category, data):
    rows=[]
    for i,r in enumerate(meta["test"][category]):
        q=PurePosixPath(r["img_path"])
        require(len(q.parts)==4 and q.parts[:2]==(category,"test") and ".." not in q.parts
                and r["cls_name"]==category and r["anomaly"]==int(q.parts[2]!="good"), f"Bad query {q}")
        rows.append({"query_id":f"{category}__{q.parts[2]}__{q.stem}",
            "query_relative_path":q.as_posix(),"label":r["anomaly"],"query_index_0based":i})
    require(len({r["query_id"] for r in rows})==len(rows) and {r["label"] for r in rows}=={0,1},
            "Non-unique query IDs or missing labels")
    return rows,np.array([str(data/r["query_relative_path"]) for r in rows]),np.array([r["label"] for r in rows])


def refs_for(meta,c,shot,seed):
    train=meta["train"][c]
    require(all(not r["anomaly"] and r["img_path"].startswith(c+"/train/good/") for r in train),
            "Reference gallery not solely normal training images")
    gen=torch.Generator().manual_seed(seed)
    return [train[i]["img_path"] for i in torch.randint(len(train),(shot,),generator=gen).tolist()]


def compare(a,b):
    require(a.shape==b.shape,"Array shape mismatch")
    return float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)))),bool(np.array_equal(a,b))


def unit(x):
    return bool(np.isfinite(x).all() and x.min()>=0 and x.max()<=1)


def formula(rows):
    x = {k:np.array([float(r[k]) for r in rows]) for k in
         ("visual_score","textual_score","pq_score","map_max","final_score")}
    require(all(unit(v) for v in x.values()),"Branch scores not finite in [0,1]")
    b = (x["visual_score"]+x["textual_score"]+x["pq_score"])/3
    with np.errstate(divide="ignore"):
        reconstructed = 2/(1/b+1/x["map_max"])
    err = compare(reconstructed,x["final_score"])[0]
    require(err<=TOL, f"Original formula fails at {err}")
    return err


def run(a,test,compiled,source_line,meta,common,k):
    start=time.monotonic()
    c,shot,seed=k
    dest=a.stage/"runs"/a.mode/c/f"shot_{shot}"/f"seed_{seed}"
    dest.mkdir(parents=True,exist_ok=False)
    data=a.original_data if a.mode=="development" else a.data
    mh=sha(data/"meta.json")
    rows,expected,labels=series(meta,c,data)
    refs=refs_for(meta,c,shot,seed)
    frozen=None
    if a.mode=="development":
        frozen=a.baseline/c/f"shot_{shot}"/f"seed_{seed}"
        cfg=read(frozen/"run.json")
        require((frozen/"SUCCESS").is_file() and (frozen/"official/SUCCESS").is_file()
                and all(cfg[k]==v for k,v in common.items()) and key(cfg)==k
                and cfg["batch_size"]==1
                and all(cfg["fixed_settings"][k]==BASE_SETTINGS[k] for k in cfg["fixed_settings"]),
                f"Frozen run cannot be matched: {frozen}")
        require(refs==read(frozen/"references.json")["paths"],f"Historical reference order mismatch: {frozen}")
    received={}
    components=[]

    def capture(q,v,t,p,m,s,_maps):
        off=len(components)
        require(list(q)==expected[off:off+len(q)].tolist(), "Captured query order changed")
        vals=[x.detach().cpu().numpy() for x in (v,t,p,m,s)]
        for i in range(len(q)):
            components.append({key:float(v[i]) for key,v in zip(
                ("visual_score","textual_score","pq_score","map_max","final_score"),vals)})

    def export(_self,result,cls,_logger=None):
        require(cls==c and not received,"Unexpected official export")
        for n in NAMES:
            value=result[n]
            received[n]=(value.astype(str) if n=="query_paths" else value.detach().cpu().numpy())
        return {}

    old_load,old_eval=test.adaptcliplib.load,test.Evaluator.run
    g=vars(test).copy()
    g.update(capture=capture,
        Dataset=lambda *p,**kw:test.Dataset(*p,**(kw|{"class_name":c})),
        PromptDataset=lambda *p,**kw:test.PromptDataset(*p,**(kw|{"class_name":c})),
        get_logger=lambda *p,**k:logging.getLogger("improvement.capture"))
    test.adaptcliplib.load=lambda _name,*p,**kw:old_load(str(a.project/"local_weights/ViT-L-14-336px.pt"),*p,**kw)
    test.Evaluator.run=export
    try:
        if shot:
            exec(compiled,g)
        else:
            # Use the unchanged official code object with the same scoped dataset wrappers.
            from types import FunctionType
            g["test"]=FunctionType(test.test.__code__,g)
        test.setup_seed(seed)
        g["test"](SimpleNamespace(image_size=518,features_list=[6,12,18,24],test_data_path=str(data),
            save_path=str(dest),dataset="mvtec",batch_size=1,k_shots=shot,seed=seed,
            vl_reduction=4,pq_mid_dim=128,pq_context=True,n_ctx=12,eval_metrics=[],
            pretrained_model="ViT-L/14@336px",visual_learner=True,textual_learner=True,pq_learner=True,
            sigma=4,fusion_type="average_mean",class_name=c,checkpoint_path=str(a.project/"local_weights/epoch_15.pth")))
    finally:
        test.adaptcliplib.load=old_load
        test.Evaluator.run=old_eval
    n=len(rows)
    require(np.array_equal(received["query_paths"],expected) and np.array_equal(received["gt_anomalys"],labels),
            "Official predictions do not match query IDs/order/labels")
    im,px,gt=(received[n] for n in ("pr_anomalys","pr_masks","gt_masks"))
    require(im.shape==(n,) and px.shape==gt.shape==(n,518,518) and im.dtype==px.dtype==np.float32
            and unit(im) and unit(px) and np.isin(gt,[0,1]).all(),"Invalid predictions or masks")
    if shot:
        prompts=dest/f"mvtec_{seed}seed_{shot}shot_test_prompts.txt"
        require(prompts.read_text().splitlines()==refs,"Official PromptDataset draw differs from expected")
        require(len(components)==n and np.array_equal(im,[r["final_score"] for r in components]) and
                np.array_equal(px.max(axis=(1,2)),[r["map_max"] for r in components]),"Bad component capture")
    errors={}
    if frozen:
        for k0 in NAMES:
            orig=array(frozen/"official"/(k0+".npy"))
            if k0 in ("pr_anomalys","pr_masks"):
                # Per image comparison avoids promoting a full map stack to float64.
                if k0=="pr_masks":
                    d=[compare(x,y) for x,y in zip(received[k0],orig)]
                    err,eq=max(x[0] for x in d),all(x[1] for x in d)
                else: err,eq=compare(received[k0],orig)
                errors[k0]={"max_abs":err,"bitwise_equal":eq}
                require(err<=TOL,f"Frozen {k0} cannot be reproduced")
            else:
                require(np.array_equal(received[k0],orig),f"Frozen {k0} changed")
        source=frozen/"official"
    else:
        for name,value in received.items():
            target=dest/(name+".npy")
            if a.mode=="heldout" and name in ("query_paths","gt_anomalys","gt_masks") and shot:
                # Labels and order are identical across shots. Share only verified
                # copies from this experiment's 0-shot, never frozen files.
                base=a.stage/"runs"/a.mode/c/"shot_0/seed_10"
                require((base/"SUCCESS").is_file(),"Run same-class zero-shot first")
                original=base/target.name
                require(np.array_equal(array(original),value),f"Shared input changed: {name}")
                os.link(original,target)
            else:
                np.save(target,value,allow_pickle=False)
            require(np.array_equal(array(target),value),f"Saved array changed: {name}")
        source=dest
    output=[]
    frozen_scores=array(source/"pr_anomalys.npy") if frozen else im
    for i,row in enumerate(rows):
        detail=(components[i]|{"baseline_final_score":float(im[i])}) if shot else {
            "original_score":float(im[i]),"map_max":float(px[i].max())}
        if shot and frozen:
            detail["baseline_final_score"]=float(frozen_scores[i])
        output.append({"category":c,"shot":shot,"seed":seed,**row,**detail})
    table=dest/("component_scores.csv" if shot else "zero_scores.csv")
    csvfile(table,output)
    csv_rows=read_csv(table)
    require(csv_rows==[{k:str(v) for k,v in row.items()} for row in output],"CSV round-trip failed")
    record={"passed":True,"category":c,"shot":shot,"seed":seed,"rows":n,"normal":int((labels==0).sum()),
        "anomalous":int((labels==1).sum()),"references":refs,"settings":BASE_SETTINGS,
        "meta_sha256":mh,"versions":common | {"meta_sha256":mh},
        "mode":a.mode,"source_main_commit":a.source_main,"exporter":receipt(Path(__file__)),
        "capture_helper":receipt(Path(__file__).with_name("diagnostic_components.py")),
        "capture_before_source_line":source_line if shot else None,
        "command_argv":[sys.executable,*sys.argv],"device":torch.cuda.get_device_name(),
        "table":receipt(table),"prediction_files":{n:receipt(source/(n+".npy")) for n in NAMES},
        "formula_max_abs_error":formula(csv_rows) if shot else None,
        "frozen_prediction_comparison":errors or None,"seconds":time.monotonic()-start}
    write_json(dest/"checks.json",record)
    (dest/"SUCCESS").touch()
    print(c,shot,seed,n,record["formula_max_abs_error"],errors,flush=True)
    gc.collect()
    torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("project","baseline","original-data","data","stage"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--source-main",required=True)
    p.add_argument("--mode",choices=("development","validation","heldout"),required=True)
    p.add_argument("--category",choices=DEV+AUX+HELDOUT)
    p.add_argument("--only",nargs=3,metavar=("CATEGORY","SHOT","SEED"))
    a=p.parse_args()
    for name in ("project","baseline","original_data","data","stage"):
        setattr(a,name,getattr(a,name).resolve(strict=True))
    require(a.stage.is_relative_to(a.project.parent/"improvement-stage"),"Use separate experiment output")
    require(torch.cuda.is_available(),"CUDA unavailable")
    common=verified_versions(a.project,a.original_data,a.baseline)
    data=a.original_data if a.mode=="development" else a.data
    if a.mode!="development":
        lock=read(data/"data_receipt.json")
        require(lock["passed"] and lock["meta"]["sha256"]==sha(data/"meta.json"),"New data unverified")
        if a.mode=="heldout":
            require(lock["scope"]=="heldout" and
                    set(lock["classes"])==set(HELDOUT),"Independent data scope mismatch")
            freeze=Path(lock["frozen_config"]["path"])
            require(receipt(freeze)==lock["frozen_config"],"Freeze changed since extraction")
            cfg=read(freeze)
            require(cfg["status"]=="frozen" and tuple(cfg["heldout_categories"])==HELDOUT and
                    cfg["evaluation"]["shots"]==[0,1,2,4] and
                    tuple(cfg["evaluation"]["few_shot_seeds"])==SEEDS and
                    cfg["evaluation"]["zero_shot_seed"]==10,"Wrong heldout protocol")
    meta=read(data/"meta.json")
    os.chdir(a.project)
    sys.path.insert(0,str(a.project))
    import test
    compiled,line=instrument(test)
    categories={"development":DEV,"validation":AUX,"heldout":HELDOUT}[a.mode]
    keys=[k for k in cohort(categories) if (not a.category or k[0]==a.category) and
        (a.mode!="development" or (k[1]!=0 and not (k[1] in (2,4) and k[2]==10)))]
    if a.only:
        wanted=(a.only[0],int(a.only[1]),int(a.only[2]))
        require(wanted in keys,"Requested group not in cohort")
        keys=[wanted]
    require(keys,"No groups selected")
    for k in keys:
        root=a.stage/"runs"/a.mode/k[0]/f"shot_{k[1]}"/f"seed_{k[2]}"
        if (root/"SUCCESS").exists():
            old=read(root/"checks.json")
            require(old["passed"] and key(old)==k and old["exporter"]["sha256"]==sha(Path(__file__))
                    and old["meta_sha256"]==sha(data/"meta.json"),"Cannot resume incompatible result")
            require(receipt(Path(old["table"]["path"]))==old["table"],"Cannot resume changed table")
            continue
        run(a,test,compiled,line,meta,common,k)


if __name__=="__main__":
    main()
