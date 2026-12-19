"""Numerical checks of published B tables, independent of the threshold scan."""

import csv
import unittest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import final_B as f

R = f.R


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class FinalChecks(unittest.TestCase):
    def test_rebuild(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "rerun"
            f.run(out)
            for name in ("summary", "degradation", "per_group", "ablation_deltas"):
                f.compare(name, rows(out / (name + ".csv")), rows(R / "B_final" / (name + ".csv")))

    def test_duplicate_or_changed(self):
        table = rows(R / "B_final/summary.csv")
        with self.assertRaises(ValueError):
            f.compare("summary", table + [table[0]], table)
        with self.assertRaises(ValueError):
            f.compare("summary", table, [{**table[0], "I-AUPR_pct_mean": "-1"}, *table[1:]])

    def test_case_directions(self):
        cases = defaultdict(list)
        for r in rows(R / "B_final/case_analysis.csv"):
            cases[r["case"]].append(r)
        counts = defaultdict(int)
        for case in cases.values():
            self.assertEqual(len(case), 2)
            a, n = sorted(case, key=lambda x: x["label"], reverse=True)
            self.assertEqual((a["label"], n["label"]), ("1", "0"))
            self.assertEqual(a["paired_id"], n["query_id"])
            self.assertEqual(a["reference_paths"], n["reference_paths"])
            sign = 1 if a["outcome"] == "improved" else -1
            self.assertGreater(sign * (float(a["adaptive_score"]) - float(n["adaptive_score"])), 0)
            self.assertLess(sign * (float(a["original_score"]) - float(n["original_score"])), 0)
            counts[sign] += 1
        self.assertEqual(counts, {-1: 2, 1: 2})

    def test_actual_scores(self):
        try:
            from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
        except ImportError:
            self.skipTest("optional scikit-learn check")
        errors = []
        for scope in ("heldout", "development"):
            groups = defaultdict(list)
            for r in rows(R / scope / "per_image.csv") + rows(
                R.parent / "data" / scope / "zero_scores.csv"
            ):
                groups[f.key(r)].append(r)
            for r in rows(R / ("B_" + scope) / "per_group.csv"):
                g = groups[f.key(r)]
                field = {
                    "zero": "original_score",
                    "original": "original_score",
                    "adaptive": "adaptive_score",
                    "fixed": "fixed_downweight",
                    "no_pq": "without_pq",
                }[r["method"]]
                y = [int(x["label"]) for x in g]
                s = [float(x[field]) for x in g]
                precision, recall, _ = precision_recall_curve(y, s)
                errors.extend(
                    [
                        abs(100 * roc_auc_score(y, s) - float(r["I-AUROC_pct"])),
                        abs(100 * auc(recall, precision) - float(r["I-AUPR_pct"])),
                    ]
                )
        self.assertEqual(len(errors), 444)
        self.assertLess(max(errors), 1e-9)
        print("sklearn metric checks", len(errors), "max error pp", max(errors))


if __name__ == "__main__":
    unittest.main()
