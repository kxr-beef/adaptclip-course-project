"""Isolate unchanged-mask PR integration deltas using the inference TorchMetrics environment."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import auc as sklearn_auc, precision_recall_curve
import torch
from torchmetrics.classification import BinaryPrecisionRecallCurve
from torchmetrics.utilities.compute import auc


def diagnose(labels, scores, official, unified):
    y = torch.from_numpy(np.asarray(labels).copy()).reshape(-1)
    s = torch.from_numpy(np.asarray(scores).copy()).reshape(-1)
    precision, recall, _ = BinaryPrecisionRecallCurve()(s, y)
    sorted_integral = auc(recall, precision, reorder=True).item()
    native_integral = auc(recall, precision, reorder=False).item()
    sort_idx = torch.argsort(recall, stable=True)
    sorted64 = torch.trapezoid(precision[sort_idx].double(), recall[sort_idx].double()).item()
    native64 = -torch.trapezoid(precision.double(), recall.double()).item()
    sklearn_prec, sklearn_rec, _ = precision_recall_curve(labels.ravel(), scores.ravel())
    independent = float(sklearn_auc(sklearn_rec, sklearn_prec))
    np.testing.assert_allclose(independent, unified, rtol=0, atol=1e-12)
    return {
        "official_pct": official * 100,
        "unified_pct": unified * 100,
        "torchmetrics_cpu_reorder_true_pct": sorted_integral * 100,
        "torchmetrics_cpu_threshold_order_pct": native_integral * 100,
        "torchmetrics_double_reorder_true_pct": sorted64 * 100,
        "torchmetrics_double_threshold_order_pct": native64 * 100,
        "torchmetrics_sorted_minus_official_pp": (sorted_integral - official) * 100,
        "torchmetrics_threshold_minus_unified_pp": (native_integral - unified) * 100,
        "equal_recall_intervals": int(torch.count_nonzero(recall[1:] == recall[:-1]).item()),
        "pr_curve_points": recall.numel(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--crosscheck", required=True, type=Path)
    ap.add_argument("--all-unified", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    torch.set_num_threads(4)
    one = json.loads(a.crosscheck.read_text(encoding="utf-8"))
    specs = [("I", "anomalys"), ("P", "masks")]
    proof = {}
    for level, suffix in specs:
        paths = one["prediction_paths"]
        labels = np.load(paths["gt_" + suffix], mmap_mode="r", allow_pickle=False)
        scores = np.load(paths["pr_" + suffix], mmap_mode="r", allow_pickle=False)
        if one["changed_mask_pixels"] != 0:
            raise ValueError("This diagnostic requires identical masks in the pilot")
        proof[level + "-AUPR"] = diagnose(labels, scores, one["original"][level + "-AUPR"],
                                           one["unified"][level + "-AUPR"])
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / "curve_diagnostic.json").open("x", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(proof, indent=2), flush=True)
    if a.all_unified:
        result = []
        for path in sorted(a.all_unified.glob("*_*shot_seed*.json")):
            row = json.loads(path.read_text(encoding="utf-8"))
            paths = row["prediction_paths"]
            labels = np.load(paths["gt_anomalys"], allow_pickle=False)
            scores = np.load(paths["pr_anomalys"], allow_pickle=False)
            result.append({k: row[k] for k in ("category", "shot", "seed")} | diagnose(
                labels, scores, row["original"]["I-AUPR"], row["unified"]["I-AUPR"]))
        if len(result) != 30:
            raise ValueError(f"Expected 30 groups, got {len(result)}")
        with (a.out / "image_curve_diagnostic_30.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)


if __name__ == "__main__":
    main()
