"""Read-only verification of checked-in C tables, using the independent B scorer."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"diagnosis"))
from analyze_reference import metrics


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["category"],int(row["shot"]),int(row["seed"])


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(folder, expected, scope):
    report=json.loads((folder/"checks.json").read_text(encoding="utf-8"))
    check(report["passed"] and report["scope"]==scope and
          report["heldout_classes_scored"]==(scope=="heldout") and
          not report["lambda_selected_or_tuned"],"Wrong scope or failed server checks")
    for n,f in report["outputs"].items():
        check(hashlib.sha256((folder/n).read_bytes()).hexdigest()==f["sha256"],f"Changed bytes: {n}")
    by=defaultdict(list)
    components=read(folder/"component_scores.csv")
    zero=read(folder/"zero_scores.csv")
    metrics_rows=read(folder/"original_metrics.csv")
    refs=read(folder/"reference_positions.csv")
    check({c for c,_,_ in map(key,metrics_rows)}==set(expected),"Wrong categories")
    check(Counter(c for c,_,_ in map(key,metrics_rows))=={c:10 for c in expected},"Wrong group counts")
    check(Counter(c for c,_,_ in map(key,zero))==expected and
          Counter(c for c,_,_ in map(key,components))=={c:9*n for c,n in expected.items()},
          "Wrong score row counts")
    for r in components+zero:
        by[key(r)].append(r)
    m={key(r):r for r in metrics_rows}
    require_same=set(m)==set(by) and len(m)==len(metrics_rows)
    check(require_same,"Unexpected or duplicate metric groups")
    slot_counts=Counter(map(key,refs))
    check(set(slot_counts)=={k for k in m if k[1]} and all(n==k[1] for k,n in slot_counts.items()),
          "Reference slots do not preserve cardinality")
    max_formula=max_metrics=0.0
    for k,rows in by.items():
        c,s,_=k
        z=by[c,0,10]
        check(len(rows)==len(z)==len({r["query_id"] for r in rows})==expected[c],"Wrong rows")
        check([r["query_index_0based"] for r in rows]==list(map(str,range(len(z)))),
              "Unexpected source order")
        join=lambda r:(r["query_id"],r["query_relative_path"],r["label"])
        check(list(map(join,rows))==list(map(join,z)),"Query/path/label mismatch")
        x=[float(r["baseline_final_score" if s else "original_score"]) for r in rows]
        check(all(0<=v<=1 for v in x),"Invalid scores")
        for r in rows if s else ():
            v,t,p,mm=(float(r[n]) for n in ("visual_score","textual_score","pq_score","map_max"))
            check(all(0<=x<=1 for x in (v,t,p,mm)),"Invalid branch")
            g=(v+t+p)/3
            f=2*g*mm/(g+mm) if g+mm>0 else 0.
            max_formula=max(max_formula,abs(f-float(r["final_score"])))
        roc,pr=metrics([int(r["label"]) for r in rows],x)
        max_metrics=max(max_metrics,abs(roc-float(m[k]["I-AUROC_pct"])),
                        abs(pr-float(m[k]["I-AUPR_pct"])))
        check(all(math.isfinite(float(m[k][n])) and 0<=float(m[k][n])<=100
                  for n in ("P-AUROC_pct","P-AUPR_pct")),"Invalid pixel metrics")
    check(max_formula<=2e-6 and max_metrics<=1e-8,"Formula or independent metrics mismatch")
    return {"groups":len(by),"component_rows":len(components),"zero_rows":len(zero),
            "reference_slots":len(refs),"max_abs_formula_score":max_formula,
            "max_abs_independent_image_metric_pp":max_metrics}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"improvement/data")
    p.add_argument("--scope",choices=("phase1","heldout"),default="phase1")
    a=p.parse_args()
    if a.scope=="heldout":
        data={"heldout":{"leather":124,"metal_nut":115,"transistor":100}}
    else:
        data={"development":{"screw":160,"bottle":83,"grid":78},
              "validation":{"carpet":117,"capsule":132}}
    print(json.dumps({k:verify(a.data/k,v,k) for k,v in data.items()},indent=2))


if __name__=="__main__":
    main()
