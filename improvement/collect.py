"""Build and verify C's two small handoffs using the unchanged unified evaluator."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from export_inputs import array, csvfile, read, read_csv, receipt, require, sha, write_json

DEV=("screw","bottle","grid")
AUX=("carpet","capsule")
HELDOUT=("leather","metal_nut","transistor")
TOL=2e-6
METRICS=("I-AUROC","I-AUPR","P-AUROC","P-AUPR")


def key(row):
    return row["category"],int(row["shot"]),int(row["seed"])


def cohort(categories):
    return [(c,s,i) for c in categories for s in (0,1,2,4)
            for i in ((10,) if s==0 else (10,20,30))]


def get_table(check, name="table"):
    expect=check[name] if name in check else check["output"]
    table=Path(expect["path"])
    require(receipt(table)==expect,"Wrong component table receipt")
    return read_csv(table)


def formula(rows):
    x=[np.array([float(r[k]) for r in rows]) for k in
       ("visual_score","textual_score","pq_score","map_max","final_score")]
    require(all(np.isfinite(q).all() and 0<=q.min()<=q.max()<=1 for q in x),"Invalid component score")
    mean=(x[0]+x[1]+x[2])/3
    with np.errstate(divide="ignore"):
        delta=float(np.max(np.abs(2/(1/mean+1/x[3])-x[4])))
    require(delta<=TOL,f"Could not reconstruct final score: {delta}")
    return delta


def assemble(a,mode,evaluator,root,out):
    categories={"development":DEV,"validation":AUX,"heldout":HELDOUT}[mode]
    data=(root/"data/mvtec") if mode=="development" else a.stage/(
        "heldout-mvtec" if mode=="heldout" else "aux-mvtec")
    meta_path=data/"meta.json"
    meta=read(meta_path)
    meta_hash=sha(meta_path)
    published_path=root/"unified-evaluation/all_30_v2/per_group.csv"
    published={key(r):r for r in read_csv(published_path)} if mode=="development" else {}
    image_path=root/"diagnosis-stage/c-full-v1/data/image_scores.csv"
    per_image={}
    if mode=="development":
        for row in read_csv(image_path):
            per_image.setdefault(key(row),[]).append(row)
        existing_path=root/"diagnosis-stage/c-components-v1/component_checks.json"
        existing=read(existing_path)
        require(existing["passed"],"Original six groups not accepted")
        six={key(r):r for r in existing["groups"]}
        require(len(six)==6,"Expected six historical groups")
    components,zeros,metrics,reference_rows,checks=[],[],[],[],[]
    reused=0
    started=time.monotonic()
    for k in cohort(categories):
        c,shot,seed=k
        dest=a.stage/"runs"/mode/c/f"shot_{shot}"/f"seed_{seed}"
        roles=("query_paths","gt_anomalys","gt_masks","pr_anomalys","pr_masks")
        old=None
        if mode=="development":
            old=root/"results/v1"/c/f"shot_{shot}"/f"seed_{seed}"
            require((old/"SUCCESS").is_file() and (old/"official/SUCCESS").is_file(),"Baseline incomplete")
            cfg=read(old/"run.json")
            require(key(cfg)==k and cfg["meta_sha256"]==meta_hash,"Wrong dev config")
            refs=read(old/"references.json")["paths"]
            source=old/"official"
            files={r:receipt(source/(r+".npy")) for r in roles}
            if shot and k in six:
                source_record=six[k]
                require(source_record["passed"] and source_record["final_bitwise_equal"]
                        and source_record["heatmaps_bitwise_equal"] and source_record["map_max_bitwise_equal"],
                        "Unverified existing component group")
                location="reuse_previous_component_export"
                reused+=1
                rows=get_table(source_record)
                require(all(source_record["baseline_files"][r]==files[r] for r in
                            ("query_paths","gt_anomalys","pr_anomalys","pr_masks")),"Existing input changed")
            elif shot:
                source_record=read(dest/"checks.json")
                require((dest/"SUCCESS").is_file() and source_record["passed"],"Development capture incomplete")
                rows=get_table(source_record)
                location="replayed_original_reference_list"
                require(source_record["prediction_files"]==files and source_record["references"]==refs,
                        "Development replay uses different source")
            else:
                rows=per_image[k]
                source_record={"output":receipt(image_path)}
                location="reuse_frozen_zero_shot"
        else:
            source_record=read(dest/"checks.json")
            require((dest/"SUCCESS").is_file() and source_record["passed"]
                    and source_record["meta_sha256"]==meta_hash and key(source_record)==k,"Aux run incomplete")
            rows=get_table(source_record)
            refs=source_record["references"]
            files=source_record["prediction_files"]
            require(all(receipt(Path(v["path"]))==v for v in files.values()),"Aux output changed")
            location="heldout_official_inference" if mode=="heldout" else "auxiliary_official_inference"
        require(len(refs)==shot,"Wrong reference count")
        for i,r in enumerate(refs,1):
            reference_rows.append(dict(category=c,shot=shot,seed=seed,position_1based=i,reference_relative_path=r))
        test = meta["test"][c]
        labels=np.asarray([r["anomaly"] for r in test],dtype=np.int64)
        paths=[str(data/r["img_path"]) for r in test]
        expected_q=[f"{c}__{Path(r['img_path']).parent.name}__{Path(r['img_path']).stem}" for r in test]
        require(len(rows)==len(test) and [r["query_id"] for r in rows]==expected_q and
                [r["query_relative_path"] for r in rows]==[r["img_path"] for r in test] and
                [int(r["label"]) for r in rows]==labels.tolist() and all(key(r)==k for r in rows),
                f"Wrong CSV count, order, identity or labels: {k}")
        load=lambda r:array(Path(files[r]["path"]))
        require(load("query_paths").tolist()==paths and np.array_equal(load("gt_anomalys"),labels),
                f"Wrong saved tests: {k}")
        im,px,gt=(load(r) for r in ("pr_anomalys","pr_masks","gt_masks"))
        require(im.shape==(len(test),) and px.shape==gt.shape==(len(test),518,518)
                and px.dtype==im.dtype==np.float32 and np.isfinite(im).all(),"Wrong prediction shapes")
        saved_score=np.array([float(r["final_score" if shot else "original_score"]) for r in rows])
        saved_max=np.array([float(r["map_max"]) for r in rows])
        score_err=float(np.max(np.abs(im-saved_score)))
        map_err=float(np.max(np.abs(px.max(axis=(1,2))-saved_max)))
        require(max(score_err,map_err)<=TOL,"Score or spatial maximum differs from frozen output")
        form_err=formula(rows) if shot else None
        img=evaluator.validate(labels,np.asarray(im,dtype=np.float64))
        if mode=="development":
            pub=published[k]
            require(json.loads(pub["references"])==refs and pub["meta_sha256"]==meta_hash,
                    "Published development version changed")
            metric={name:float(pub[name+"_pct"]) for name in METRICS}
            require(max(abs(metric["I-"+m]-100*img[m]) for m in ("AUROC","AUPR"))<1e-8,
                    "Image metrics do not match published frozen results")
            mask_difference=0  # Previously verified by the frozen unified evaluation.
        else:
            new=np.zeros(gt.shape,dtype=np.uint8)
            for i,q in enumerate(test):
                if q["anomaly"]:
                    with Image.open(data/q["mask_path"]) as pic:
                        mask=pic.convert("L").point(lambda v:255 if v else 0)
                        new[i]=np.asarray(mask.resize((518,518),Image.Resampling.BILINEAR))>127.5
            mask_difference=int(np.count_nonzero(new!=gt))
            require(mask_difference==0,"Auxiliary unified mask differs from original evaluator labels")
            require(np.isfinite(px).all() and 0<=px.min()<=px.max()<=1,"Invalid auxiliary maps")
            rank=-px.ravel()
            rank.sort()
            pixel=evaluator.metrics(new,px,rank)
            metric={"I-"+m:100*img[m] for m in ("AUROC","AUPR")} | {
                    "P-"+m:100*pixel[m] for m in ("AUROC","AUPR")}
            del rank,new
        identity={"category":c,"shot":shot,"seed":seed}
        for i,(v,t) in enumerate(zip(rows,test)):
            core=identity | {f:v[f] for f in ("query_id","query_relative_path","label")} | {"query_index_0based":i}
            if shot:
                components.append(core | {f:v[f] for f in (
                    "visual_score","textual_score","pq_score","map_max","final_score")} |
                    {"baseline_final_score":float(im[i])})
            else:
                zeros.append(core | {"original_score":v["original_score"],"map_max":v["map_max"]})
        metrics.append(identity | {"query_count":len(test),"normal_count":int((labels==0).sum()),
            "anomalous_count":int(labels.sum())} | {m+"_pct":v for m,v in metric.items()} |
            {"meta_sha256":meta_hash,"original_heatmap_path":files["pr_masks"]["path"],
             "original_heatmap_sha256":files["pr_masks"]["sha256"],"metric_source":location})
        checks.append(identity | {"passed":True,"rows":len(test),"method":location,
          "image_paths_labels_and_order":True,"reference_paths_with_replacement":refs,
          "reference_count_duplicates":len(refs)-len(set(refs)),"formula_max_abs":form_err,
          "table_score_vs_original_max_abs":score_err,"table_map_max_vs_original_max_abs":map_err,
          "pixel_mask_diff":mask_difference,"metrics_pct":metric,
          "source_record":source_record.get("table",source_record.get("output")),
          "prediction_files":files,"sources_full_prediction_paths_unchanged":True} |
          ({"capture_receipt":receipt(dest/"checks.json"), "capture_versions":source_record["versions"],
            "capture_command_argv":source_record["command_argv"],
            "capture_seconds":source_record["seconds"]} if mode=="heldout" else {}))
        print(mode,*k,len(test),flush=True)
    require(len(checks)==len(cohort(categories)),"Wrong stage group total")
    out.mkdir(parents=True,exist_ok=False)
    tables={"component_scores.csv":components,"zero_scores.csv":zeros,
            "original_metrics.csv":metrics,"reference_positions.csv":reference_rows}
    for f,rows in tables.items():
        csvfile(out/f,rows)
        require(len(read_csv(out/f))==len(rows),"Unexpected CSV row count")
    report={"passed":True,"scope":mode,"source_main_commit":a.source_main,"command_argv":[sys.executable,*sys.argv],
        "elapsed_seconds":time.monotonic()-started,"meta":receipt(meta_path),"exporter":receipt(Path(__file__)),
        "evaluator":receipt(a.evaluator),"tolerance_score_0_to_1":TOL,
        "frozen_inference_versions":{k:read(root/"results/v1/screw/shot_4/seed_10/run.json")[k]
          for k in ("source_sha256","weights_manifest_sha256","environment_sha256","runner_sha256")},
        "published_unified_metrics":receipt(published_path) if published else None,
        "row_counts":{f:len(rows) for f,rows in tables.items()},"reused_component_groups":reused,
        "auxiliary_data_receipt":read(data/"data_receipt.json") if mode!="development" else None,
        "groups":checks,"outputs":{f:receipt(out/f) for f in tables},
        "heldout_classes_scored":mode=="heldout","lambda_selected_or_tuned":False}
    write_json(out/"checks.json",report)
    if mode!="development":
        (out/"meta.json").write_bytes(meta_path.read_bytes())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("stage","out","adapter-dir","evaluator"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--source-main",required=True)
    p.add_argument("--scope",choices=("phase1","heldout"),default="phase1")
    a=p.parse_args()
    a.stage=a.stage.resolve(strict=True)
    sys.path.insert(0,str(a.adapter_dir))
    from replay_saved import load_upstream
    evaluator=load_upstream(a.evaluator)
    for mode in (("heldout",) if a.scope=="heldout" else ("development","validation")):
        assemble(a,mode,evaluator,a.stage.parent.parent,a.out/mode)


if __name__=="__main__":
    main()
