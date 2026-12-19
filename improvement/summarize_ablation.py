"""Summarize frozen development and heldout ablations; validation excluded."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ("zero", "original", "fixed", "no_pq", "adaptive")
METRICS = ("I-AUROC", "I-AUPR", "P-AUROC", "P-AUPR")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {"development": ROOT/"results/B_development/per_group.csv",
             "heldout": ROOT/"results/A_heldout_check/per_group.csv"}
    rows = []
    for scope, path in paths.items():
        rr = read(path)
        if len(rr) != 111 or any(r["scope"] != scope for r in rr):
            raise ValueError("Incomplete scope")
        rows += rr
    keys = {(r["scope"], r["category"], int(r["shot"]), int(r["seed"]), r["method"]) for r in rows}
    if len(keys) != 222:
        raise ValueError("Duplicate groups")
    summary, comparison, degradation = [], [], []
    for scope in (*paths, "combined"):
        subset = [r for r in rows if scope == "combined" or r["scope"] == scope]
        for cat in (*sorted({r["category"] for r in subset}), "ALL"):
            cohort = [r for r in subset if cat == "ALL" or r["category"] == cat]
            for shot in ("ALL", "1", "2", "4", "0"):
                group = [r for r in cohort if (r["shot"] != "0" if shot == "ALL" else r["shot"] == shot)]
                for method in METHODS:
                    selected = [r for r in group if r["method"] == method]
                    if not selected:
                        continue
                    out = dict(scope=scope, category=cat, shot=shot, method=method, groups=len(selected))
                    for metric in METRICS:
                        field = metric+"_pct"
                        values = [float(r[field]) for r in selected]
                        seed_means = [statistics.mean(float(r[field]) for r in selected if r["seed"] == seed)
                                      for seed in sorted({r["seed"] for r in selected})]
                        out[field+"_mean"] = statistics.mean(values)
                        out[field+"_sd_pp"] = statistics.stdev(seed_means) if len(seed_means)>1 else ""
                    summary.append(out)
                    if method != "zero":
                        for metric in METRICS[:2]:
                            delta = [float(r[metric+"_vs_zero_pp"]) for r in selected]
                            losses = [-x for x in delta if x < -1e-9]
                            degradation.append(dict(scope=scope,category=cat,shot=shot,method=method,metric=metric,
                                                    n_groups=len(delta),below_zero=len(losses),mean_loss_pp=statistics.mean(losses) if losses else "",
                                                    max_loss_pp=max(losses,default="")))
                adaptive = {(r["category"],r["shot"],r["seed"]):r for r in group if r["method"]=="adaptive"}
                if not adaptive:
                    continue
                for method in ("original","fixed","no_pq"):
                    controls = {(r["category"],r["shot"],r["seed"]):r for r in group if r["method"]==method}
                    if controls.keys()!=adaptive.keys():
                        raise ValueError("Mismatched paired groups")
                    for metric in METRICS[:2]:
                        field=metric+"_pct"
                        delta=[float(adaptive[k][field])-float(controls[k][field]) for k in controls]
                        wins=sum(d>1e-9 for d in delta)
                        losses=sum(d<-1e-9 for d in delta)
                        comparison.append(dict(scope=scope,category=cat,shot=shot,control=method,metric=metric,
                                               groups=len(delta),mean_delta_pp=statistics.mean(delta),wins=wins,ties=len(delta)-wins-losses,losses=losses))
    args.out.mkdir(parents=True,exist_ok=False)
    write(args.out/"per_group.csv",rows)
    write(args.out/"summary.csv",summary)
    write(args.out/"ablation_deltas.csv",comparison)
    write(args.out/"degradation.csv",degradation)
    audit={"source_sha256_lf":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in paths.values()},
           "groups":60,"method_rows":len(rows),"validation_included":False,"comparison_tolerance_pp":1e-9,
           "heldout_status":"A local evaluation; B independent heldout verification pending"}
    (args.out/"checks.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
