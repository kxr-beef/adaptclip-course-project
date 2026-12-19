"""Select a shared lambda on the two predeclared auxiliary categories."""
import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from fuse import prepare, read_rows
from verify_handoff import verify
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diagnosis"))
from analyze_image import metrics, write_csv

LAMBDAS = (0, 1, 3, 5, 10)
EXPECTED = {"carpet": 117, "capsule": 132}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    data = Path("improvement/data/validation")
    audit = verify(data, EXPECTED)
    components = read_rows(data / "component_scores.csv")
    zero = read_rows(data / "zero_scores.csv")
    original = {(r["category"], int(r["shot"]), int(r["seed"])): r
                for r in read_rows(data / "original_metrics.csv")}
    expected_groups = {(c, k, s) for c in EXPECTED for k in (1, 2, 4) for s in (10, 20, 30)}
    results, candidates, weight_summary = [], [], []
    for lam in LAMBDAS:
        rows, _ = prepare(components, zero, lam)
        groups = defaultdict(list)
        for r in rows:
            groups[r["category"], r["shot"], r["seed"]].append(r)
        if set(groups) != expected_groups:
            raise ValueError("Incorrect validation group coverage")
        for key, rr in sorted(groups.items()):
            c, k, s = key
            methods = {"adaptive": "adaptive_score"}
            if lam == 0:
                methods.update(original="original_score", no_pq="without_pq",
                               fixed="fixed_downweight")
            for method, col in methods.items():
                auc, pr, _ = metrics([r["label"] for r in rr], [r[col] for r in rr])
                results.append(dict(category=c, shot=k, seed=s, method=method,
                                    lambda_value=lam if method == "adaptive" else "",
                                    n=len(rr), I_AUROC_pct=100*auc, I_AUPR_pct=100*pr,
                                    P_AUROC_pct=original[key]["P-AUROC_pct"],
                                    P_AUPR_pct=original[key]["P-AUPR_pct"]))
            weights = [r["w"] for r in rr]
            weight_summary.append(dict(category=c, shot=k, seed=s, lambda_value=lam,
                                       min_weight=min(weights), mean_weight=statistics.mean(weights),
                                       max_weight=max(weights)))
        selected = [r for r in results if r["method"] == "adaptive" and r["lambda_value"] == lam]
        candidates.append(dict(lambda_value=lam, groups=len(selected),
                               I_AUROC_mean_pct=statistics.mean(r["I_AUROC_pct"] for r in selected),
                               I_AUPR_mean_pct=statistics.mean(r["I_AUPR_pct"] for r in selected),
                               **{f"{c}_I_AUROC_mean_pct": statistics.mean(r["I_AUROC_pct"] for r in selected if r["category"] == c) for c in EXPECTED}))
    for c in EXPECTED:
        z = original[c, 0, 10]
        results.append(dict(category=c, shot=0, seed=10, method="zero", lambda_value="",
                            n=EXPECTED[c], I_AUROC_pct=float(z["I-AUROC_pct"]),
                            I_AUPR_pct=float(z["I-AUPR_pct"]), P_AUROC_pct=z["P-AUROC_pct"],
                            P_AUPR_pct=z["P-AUPR_pct"]))
    best = max(candidates, key=lambda r: (r["I_AUROC_mean_pct"], -r["lambda_value"]))
    args.out.mkdir(parents=True)
    write_csv(args.out / "candidates.csv", candidates)
    write_csv(args.out / "per_group.csv", results)
    write_csv(args.out / "weights.csv", weight_summary)
    proposed = {
        "status": "pending_independent_B_verification", "lambda_value": best["lambda_value"],
        "candidate_lambdas": list(LAMBDAS), "fixed_weight": 1/6,
        "formula": "b=(v+t)/2; d=abs(p-b); w=exp(-lambda*d)/3; S=H((1-w)*b+w*p,m)",
        "validation_categories": list(EXPECTED), "development_categories": ["screw","bottle","grid"],
        "heldout_categories": ["leather","metal_nut","transistor"],
        "selection_rule": "maximize unrounded equal-weight mean I-AUROC across 18 validation few-shot groups; exact ties choose smaller lambda",
        "selected_result": best, "handoff_audit": audit,
        "input_sha256_lf": {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sorted(data.iterdir()) if p.is_file()},
    }
    (args.out / "proposed_config.json").write_text(json.dumps(proposed, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(candidates, indent=2))
    print("Selected:", best["lambda_value"])


if __name__ == "__main__":
    main()
