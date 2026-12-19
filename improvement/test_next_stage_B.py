"""B2 and B3 regression tests. No heldout inputs."""

import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import check_validation_B as v
import evaluate as b
import evaluate_cross_category as cross
import fuse
from check_handoff_B import load

from diagnosis.analyze_reference import read

VALID = cross.HERE / "results/validation"
DEV = cross.HERE / "data/development"


class TestValidation(unittest.TestCase):
    def test_exact_ties_and_no_gain(self):
        scores = {x: Fraction(99) for x in b.LAMBDAS}
        self.assertEqual(v.choose(scores), 0)
        scores[5] = scores[10] = scores[5] + Fraction(1, 10**18)
        self.assertEqual(v.choose(scores), 5)
        del scores[0]
        with self.assertRaises(ValueError):
            v.choose(scores)

    def test_half_credit(self):
        self.assertEqual(v.exact_roc([0, 1, 1], [0.5, 0.5, 1]), 75)
        changes = b.compare([0, 1, 1], [0.5, 0.5, 1], [0.5, 1, 0.5], 0)
        self.assertEqual([changes[k] for k in ("half_up", "half_down", "unchanged")], [1, 1, 0])

    def test_proposal_and_hash_rejection(self):
        proof = load(VALID / "independent_checks.json")
        with TemporaryDirectory() as tmp:
            args = (Path(tmp), proof["per_group"], proof["comparison"], proof["independent_lambda"])
            with self.assertRaisesRegex(ValueError, "input hashes"):
                v.compare_a(*args, {})
            proof["per_group"][0]["I-AUROC_pct"] -= 1
            with self.assertRaisesRegex(ValueError, "I-AUROC"):
                v.compare_a(*args, proof["inputs_sha256_lf"])

    def test_freeze(self):
        config = load(VALID / "proposed_config.json")
        proof = load(VALID / "independent_checks.json")
        with self.assertRaisesRegex(ValueError, "freeze required"):
            cross.frozen_lambda(config, proof)
        config["status"] = "frozen"
        self.assertEqual(cross.frozen_lambda(config, proof), proof["independent_lambda"])
        for field, value in [
            ("lambda_value", 1),
            ("formula", "changed"),
            ("fixed_weight", 0),
            ("heldout_categories", []),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                cross.frozen_lambda({**config, field: value}, proof)

    def test_no_read_before_freeze(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(cross, "HERE", Path(tmp)),
            patch.object(cross, "inputs") as reader,
        ):
            with self.assertRaises(FileNotFoundError):
                cross.analyze("heldout", Path(tmp), Path(tmp), 10)
            reader.assert_not_called()


class TestStatistics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(DEV / "component_scores.csv")
        cls.zero = read(DEV / "zero_scores.csv")
        cls.scored, _ = fuse.prepare(cls.rows, cls.zero, 3)

    def test_invalid_A_rows(self):
        k = b.prior.key(self.rows[0])
        group = b.grouped(self.rows)[k]
        scored = [{**x, "label": str(x["label"])} for x in b.grouped(self.scored)[k]]
        zero = [float(x["zero_original"]) for x in scored]
        for invalid in [scored[:-1], scored + [scored[0]], scored[::-1], [scored[0], *scored[:-1]]]:
            with self.assertRaises(ValueError):
                cross.aligned_scores(group, invalid, k, zero, 3)
        for field in (
            "w",
            "fixed_downweight",
            "map_max",
            "lambda_value",
            "adaptive_score",
            "zero_original",
            "query_id",
            "label",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                cross.aligned_scores(group, [{**scored[0], field: "nan"}, *scored[1:]], k, zero, 3)

    def test_macro_sd(self):
        rows = [
            {
                "category": c,
                "shot": shot,
                "seed": seed,
                "method": "fixed",
                "n": n,
                "I-AUROC_pct": base + i,
                "I-AUROC_vs_zero_pp": i,
                "I-AUPR_vs_zero_pp": i,
            }
            for c, n, base in [("a", 100, 10), ("b", 1, 80)]
            for i, seed in enumerate([10, 20, 30])
            for shot in [1, 2, 4]
        ]
        out = cross.macro(rows)
        self.assertEqual(len(out), 4)
        for r in out:
            self.assertEqual(r["I-AUROC_pct_mean"], 46)
            self.assertEqual(r["I-AUROC_pct_sd_pp"], 1)
            self.assertEqual(r["n_seeds"], 3)

    def test_development(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "scores.csv"
            b.write_table(p, self.scored)
            tables, report = cross.analyze("development", DEV, p, 3)
        self.assertEqual(report["C_groups"], 30)
        self.assertEqual(
            report["table_rows"],
            {"per_group": 111, "summary": 56, "degradation": 80, "pair_changes": 216},
        )
        self.assertLess(report["max_pair_identity_error_pp"], 1e-9)
        rows = tables["per_group"]
        self.assertEqual(sum(r["method"] == "zero" for r in rows), 3)
        for k, items in b.grouped(rows).items():
            if k[1]:
                self.assertEqual({x["method"] for x in items}, set(cross.METHODS))
                self.assertEqual(len({x["heatmap_sha256"] for x in items}), 1)
                for f in b.METRICS[2:]:
                    self.assertTrue(all(x[f + "_vs_original_pp"] == 0 for x in items))
        for r in tables["pair_changes"]:
            self.assertEqual(r["pairs"], r["improved"] + r["degraded"] + r["unchanged"])
        for r in tables["degradation"]:
            self.assertEqual(r["n_groups"], 27 if r["category"] == "ALL" else 3)
            self.assertEqual(r["n_groups"], r["below_zero"] + r["above_zero"] + r["tied_zero"])

    def test_missing_A_group(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "scores.csv"
            b.write_table(p, self.scored[:1])
            with self.assertRaisesRegex(ValueError, "group coverage"):
                cross.analyze("development", DEV, p, 3)


if __name__ == "__main__":
    unittest.main()
