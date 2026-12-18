"""Capture the original few-shot image fusion inputs without editing AdaptCLIP."""
import argparse
import ast
import csv
import gc
import hashlib
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from export_inputs import CLASS_COUNTS, array, csvfile, make_queries, path_checked
from export_inputs import read, receipt, require, sha, write_json


SEED = 10
PILOT = ("screw", 4)
GROUPS = [(c, shot) for c in CLASS_COUNTS for shot in (2, 4)]
FIELDS = ("visual_score", "textual_score", "pq_score", "map_max")
RANGE = 2e-6


def verified_versions(project, data, baseline):
    cfg = read(baseline/"screw/shot_4/seed_10/run.json")
    common = {k:cfg[k] for k in ("source_sha256", "runner_sha256",
                "weights_manifest_sha256", "environment_sha256", "meta_sha256")}
    manifest = project.parent/"source_sha256.txt"
    require(sha(manifest) == common["source_sha256"], "Source manifest changed")
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(sha(project.parent/name) == expected, f"Source file changed: {name}")
    weights = project.parent/"weights_sha256.json"
    require(sha(weights) == common["weights_manifest_sha256"], "Weight manifest changed")
    for name, digest in read(weights).items():
        require(sha(project/"local_weights"/name) == digest, f"Weight changed: {name}")
    require(sha(data/"meta.json") == common["meta_sha256"], "meta changed")
    freeze = subprocess.check_output([sys.executable,"-m","pip","freeze","--all"])
    require(hashlib.sha256(freeze).hexdigest() == common["environment_sha256"],
            "Live environment changed")
    return common


def instrument(test):
    # Execute the exact verified file, adding only a read-only capture before the
    # per-query append. Use a copied globals dictionary so the file stays untouched.
    src = Path(test.__file__)
    module = ast.parse(src.read_bytes(), filename=str(src))
    matches = [n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=="test"]
    require(len(matches)==1, "Unexpected test structure")
    fun = matches[0]
    hook = ast.parse("capture(query_path, global_vl_score, global_tl_score, "
                     "global_pq_score, anomaly_map_max, image_anomaly_pred, pixel_anomaly_map)").body[0]
    locations = []
    for stmt in fun.body:
        if not isinstance(stmt, ast.For):
            continue
        for i,line in enumerate(stmt.body):
            if (isinstance(line,ast.Expr) and isinstance(line.value,ast.Call)
                and isinstance(line.value.func,ast.Attribute) and line.value.func.attr=="append"
                and isinstance(line.value.func.value,ast.Name) and line.value.func.value.id=="sample_ids"):
                locations.append((stmt.body,i,line))
    require(len(locations)==1, "Component capture location changed")
    body,i,line = locations[0]
    body.insert(i,ast.copy_location(hook,line))
    compiled=compile(ast.fix_missing_locations(ast.Module(body=[fun],type_ignores=[])),str(src),"exec")
    return compiled, line.lineno


def compare(a,b):
    require(a.shape == b.shape, "Shape mismatch while comparing prediction")
    return float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)))), np.array_equal(a,b)


def one(a, common, meta, test, compiled, line, category, shot, output):
    start=time.monotonic()
    run=a.baseline/category/f"shot_{shot}"/"seed_10"
    official=run/"official"
    require(all((d/"SUCCESS").is_file() for d in (run,official)), f"Baseline incomplete: {run}")
    cfg=read(run/"run.json")
    require(all(cfg[k]==v for k,v in common.items()), f"Baseline changed: {run}")
    require((cfg["category"],cfg["shot"],cfg["seed"],cfg["batch_size"])==(category,shot,SEED,1),
            "Wrong frozen baseline configuration")
    require(cfg["fixed_settings"]==dict(image_size=518,feature_layers=[6,12,18,24],
            DPAM_layer=20,pq_context=True,sigma=4), "Baseline settings mismatch")
    rows, expected, labels = make_queries(a.data,meta,category)
    names=("query_paths","gt_anomalys","pr_anomalys","pr_masks")
    paths={name:official/f"{name}.npy" for name in names}
    path_checked(paths["query_paths"],expected)
    require(np.array_equal(array(paths["gt_anomalys"]),labels), "Saved labels differ")
    stored_scores, stored_maps=array(paths["pr_anomalys"]),array(paths["pr_masks"])
    require(stored_scores.shape==(len(rows),) and stored_maps.shape==(len(rows),518,518)
            and stored_scores.dtype==stored_maps.dtype==np.float32, "Wrong saved array shape/dtype")
    refs_path=run/"references.json"
    refs=read(refs_path)["paths"]
    require(len(refs)==shot, "Wrong reference count")
    output.mkdir()
    capture_rows=[]
    max_map_error=0.0
    maps_equal=True

    def capture(q,visual,textual,pq,m,score,maps):
        nonlocal max_map_error,maps_equal
        off=len(capture_rows)
        require(list(q)==expected[off:off+len(q)].tolist(), "Re-run query order changed")
        values=[x.detach().cpu().numpy() for x in (visual,textual,pq,m,score)]
        img=maps.detach().cpu().numpy()
        baseline=stored_maps[off:off+len(q)]
        err,eq=compare(img,baseline)
        max_map_error=max(max_map_error,err)
        maps_equal &= eq
        for i in range(len(q)):
            capture_rows.append(dict(zip((*FIELDS,"final_score"), [float(v[i]) for v in values])))

    def no_metric(*args,**kwargs):
        return {}

    source_loader=test.adaptcliplib.load
    source_evaluation=test.Evaluator.run
    g=vars(test).copy()
    g.update(
        capture=capture,
        Dataset=lambda *p,**k:test.Dataset(*p,**(k|{"class_name":category})),
        PromptDataset=lambda *p,**k:test.PromptDataset(*p,**(k|{"class_name":category})),
        get_logger=lambda *p,**k:logging.getLogger("components."+category+str(shot)),
    )
    test.adaptcliplib.load=lambda _name,*p,**k:source_loader(
        str(a.project/"local_weights/ViT-L-14-336px.pt"),*p,**k)
    test.Evaluator.run=no_metric
    try:
        exec(compiled,g)
        test.setup_seed(SEED)
        g["test"](SimpleNamespace(image_size=518,features_list=[6,12,18,24],test_data_path=str(a.data),
            save_path=str(output),dataset="mvtec",batch_size=1,k_shots=shot,seed=SEED,
            vl_reduction=4,pq_mid_dim=128,pq_context=True,n_ctx=12,eval_metrics=[],
            pretrained_model="ViT-L/14@336px",visual_learner=True,textual_learner=True,pq_learner=True,
            sigma=4,fusion_type="average_mean",class_name=category,
            checkpoint_path=str(a.project/"local_weights/epoch_15.pth")))
    finally:
        test.adaptcliplib.load=source_loader
        test.Evaluator.run=source_evaluation
    prompts=output/f"mvtec_10seed_{shot}shot_test_prompts.txt"
    saved_prompts=official/prompts.name
    require(prompts.read_text().splitlines()==saved_prompts.read_text().splitlines()==refs,
            "Replay prompt order or repeated slots changed")
    require(len(capture_rows)==len(rows),"Incomplete captures")
    out=[{"category":category,"shot":shot,"seed":SEED,**q,**components,
          "baseline_final_score":float(stored_scores[i])}
         for i,(q,components) in enumerate(zip(rows,capture_rows))]
    target=output/"component_scores.csv"
    csvfile(target,out)
    with target.open(encoding="utf-8",newline="") as f:
        reread=list(csv.DictReader(f))
    require(reread==[{k:str(v) for k,v in r.items()} for r in out], "CSV round trip changed rows")
    v,t,p,m,s=(np.array([float(r[k]) for r in reread]) for k in (*FIELDS,"final_score"))
    require(all(np.isfinite(x).all() and 0 <= x.min() <= x.max() <= 1 for x in (v,t,p,m,s)),
            "Invalid branch values")
    branch=(v+t+p)/3
    with np.errstate(divide="ignore"):
        rebuilt=2/(1/branch+1/m)
    gpu=[torch.as_tensor(x,device="cuda",dtype=torch.float32) for x in (v,t,p,m)]
    exact=test.fusion_fun([test.fusion_fun(gpu[:3],fusion_type="average_mean"),gpu[3]],
                          fusion_type="harmonic_mean").cpu().numpy()
    exact_err,exact_eq=compare(exact,s)
    err,eq=compare(s,stored_scores)
    m_err,m_eq=compare(m,stored_maps.max(axis=(1,2)))
    diff=float(np.max(np.abs(rebuilt-s)))
    require(max(exact_err,err,m_err,diff,max_map_error) <= RANGE,
            f"Fusion/prediction exceeds {RANGE}: {exact_err,err,m_err,diff,max_map_error}")
    result={"passed":True,"category":category,"shot":shot,"seed":SEED,"rows":len(rows),
            "reference_relative_paths":refs, "hook_before_line":line,
            "baseline_files":{k:receipt(x) for k,x in paths.items()} |
                {"run":receipt(run/"run.json"),"references":receipt(refs_path),
                 "prompt_order":receipt(saved_prompts)},
            "replay_prompt_order":receipt(prompts),"output":receipt(target),
            "max_abs_float64_formula_vs_final":diff,
            "max_abs_official_float32_formula_vs_final":exact_err,"official_formula_bitwise_equal":exact_eq,
            "max_abs_replay_final_vs_baseline":err,"final_bitwise_equal":eq,
            "max_abs_replay_map_max_vs_baseline":m_err,"map_max_bitwise_equal":m_eq,
            "max_abs_replay_heatmaps_vs_baseline":max_map_error,"heatmaps_bitwise_equal":maps_equal,
            "labels_and_query_order_verified":True,
            "wall_seconds":time.monotonic()-start}
    write_json(output/"check.json",result)
    print(category,shot,"accepted:",
          {k:result[k] for k in result if k.startswith("max_abs_")},flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return out,result


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    for k in ("project","data","baseline","out"):
        arg.add_argument("--"+k,required=True,type=Path)
    arg.add_argument("--source-main",required=True)
    arg.add_argument("--scope",choices=("pilot","remaining"),required=True)
    a=arg.parse_args()
    a.project,a.data,a.baseline,a.out=[p.resolve(strict=True) for p in
        (a.project,a.data,a.baseline,a.out)]
    require(a.out.is_relative_to(a.project.parent/"diagnosis-stage"),"Use separate diagnosis-stage directory")
    require(torch.cuda.is_available(),"CUDA unavailable")
    common=verified_versions(a.project,a.data,a.baseline)
    meta=read(a.data/"meta.json")
    os.chdir(a.project)
    sys.path.insert(0,str(a.project))
    import test
    compiled,line=instrument(test)
    start=time.monotonic()
    all_rows,checks=[],[]
    provenance={"exporter":receipt(Path(__file__)),"export_helpers":receipt(Path(__file__).with_name("export_inputs.py")),
                "source_main_commit":a.source_main,"frozen_inference_versions":common,
                "official_test":receipt(Path(test.__file__)),"argv":[sys.executable,*sys.argv],
                "device":torch.cuda.get_device_name(0),"torch":torch.__version__,
                "image_size":518,"feature_layers":[6,12,18,24],"DPAM_layer":20,
                "pq_context":True,"sigma":4,"batch_size":1,"fusion_type":"average_mean",
                "formula":"H((visual_score+textual_score+pq_score)/3,map_max), H(a,b)=2/(1/a+1/b)",
                "abs_tolerance_0_to_1":RANGE,"target_labels_used_for_tuning":False}
    if a.scope=="remaining":
        pilot=a.out/"pilot_acceptance.json"
        old=read(pilot)
        require(old["passed"] and old["provenance"]["exporter"]==provenance["exporter"]
                and old["provenance"]["frozen_inference_versions"]==common,
                "Run and independently check the pilot before the remaining five groups")
    for c,s in ([PILOT] if a.scope=="pilot" else GROUPS):
        output=a.out/f"{c}_{s}shot_seed10"
        if a.scope=="remaining" and (c,s)==PILOT:
            check=read(output/"check.json")
            require(receipt(output/"component_scores.csv")==check["output"],"Pilot CSV changed")
            with (output/"component_scores.csv").open(encoding="utf-8",newline="") as f:
                rows=list(csv.DictReader(f))
        else:
            rows,check=one(a,common,meta,test,compiled,line,c,s,output)
        all_rows.extend(rows)
        checks.append(check)
    report={"passed":True,"provenance":provenance,"rows":len(all_rows),"groups":checks,
            "elapsed_seconds":time.monotonic()-start}
    if a.scope=="pilot":
        require(len(all_rows)==160,"Pilot expected 160 rows")
        write_json(a.out/"pilot_acceptance.json",report)
    else:
        require(len(all_rows)==642 and len(checks)==6,"Expected six groups and 642 rows")
        csvfile(a.out/"component_scores.csv",all_rows)
        report["final_table"]=receipt(a.out/"component_scores.csv")
        report["pilot_acceptance"]=receipt(a.out/"pilot_acceptance.json")
        write_json(a.out/"component_checks.json",report)


if __name__=="__main__":
    main()
