"""Independent hand cases, negative checks, and full B1 sample integration."""

import math
import tempfile
import unittest
from pathlib import Path

import evaluate as b


class TestMetric(unittest.TestCase):
    def test_hand_computed_areas(self):
        y = [1, 0, 1, 0]
        roc, pr = b.metrics(y, [0.9, 0.8, 0.7, 0.6])
        self.assertEqual(roc, 75)
        self.assertAlmostEqual(pr, 100 * 19 / 24)
        self.assertNotAlmostEqual(pr, 100 * 5 / 6)  # non-interpolated AP

    def test_tie_block_permutation(self):
        for y in ([1, 1, 0, 0], [1, 0, 1, 0]):
            roc, pr = b.metrics(y, [0.9, 0.8, 0.8, 0.1])
            self.assertEqual(roc, 87.5)
            self.assertAlmostEqual(pr, 100 * 11 / 12)
        self.assertEqual(b.metrics([1, 0], [0.2, 0.2]), (50, 75))

    def test_no_rounding_before_ranking(self):
        self.assertEqual(b.metrics([0, 1], [0.5, 0.5000000001]), (100, 100))
        self.assertEqual(b.metrics([0, 1], [0.5000000001, 0.5]), (0, 25))

    def test_bad_inputs(self):
        for y, s in [
            ([0], [0]),
            ([0, 1], [0]),
            ([2, 0], [1, 0]),
            ([0, 1], [math.nan, 0]),
            ([0, 1], [math.inf, 1]),
            ([1, 0], [1.01, 0]),
        ]:
            with self.assertRaises(ValueError):
                b.metrics(y, s)

    def test_pair_half_credit_and_cancellation(self):
        r = b.compare([1, 0, 1, 0], [0.9, 0.8, 0.8, 0.1], [0.9, 0.8, 0.7, 0.1], -12.5)
        self.assertEqual((r["half_down"], r["loss_credit"]), (1, 0.5))
        r = b.compare([1, 0, 1, 0], [1, 0.5, 0, 0.5], [0, 0.5, 1, 0.5], 0)
        self.assertEqual((r["improved"], r["degraded"]), (2, 2))

    def test_sd_and_loss_denominator(self):
        rows = [
            dict(
                category="fixture",
                shot=2,
                seed=i,
                method="test",
                **{"I-AUROC_vs_zero_pp": x, "I-AUPR_vs_zero_pp": -x},
            )
            for i, x in enumerate([-2, 0, 2])
        ]
        summary, losses = b.aggregate(rows)
        self.assertEqual(summary[0]["I-AUROC_vs_zero_pp_sd_pp"], 2)
        self.assertEqual(losses[0]["mean_loss_pp"], 2)
        self.assertEqual(losses[0]["tied_zero"], 1)
        self.assertIsNone(b.aggregate(rows[:1])[0][0]["I-AUROC_vs_zero_pp_sd_pp"])
        self.assertIsNone(b.aggregate(rows[1:])[1][0]["worst_loss_pp"])
        with self.assertRaises(ValueError):
            b.aggregate([rows[0], rows[0]])


class TestFusion(unittest.TestCase):
    def test_all_zero_and_zero_map(self):
        for x in ((0, 0, 0, 0), (0, 0, 0, 0.7), (1, 1, 1, 0)):
            r = b.fuse(*x)
            self.assertEqual([r[f"adaptive_{l}"] for l in b.LAMBDAS], [0] * 5)
            self.assertEqual(r["fixed"], 0)
            self.assertEqual(r["no_pq"], 0)

    def test_weight_and_endpoints(self):
        r = b.fuse(1, 1, 0, 1)
        self.assertAlmostEqual(r["original_formula"], 0.8)
        self.assertAlmostEqual(r["no_pq"], 1)
        self.assertAlmostEqual(r["fixed"], 10 / 11)
        self.assertAlmostEqual(r["adaptive_0"], 0.8)
        self.assertAlmostEqual(r["w_10"], math.exp(-10) / 3)
        s = b.fuse(0.5, 0.5, 0.5, 0.5)
        for l in b.LAMBDAS:
            self.assertEqual(s[f"w_{l}"], 1 / 3)
            self.assertEqual(s[f"adaptive_{l}"], 0.5)
        with self.assertRaises(ValueError):
            b.fuse(0.5, 1, -0.1, 0)

    def test_reference_oracle_equivalence(self):
        for v, t, p, m in ((0.2, 0.6, 0.8, 0.1), (0.9, 0.8, 0.3, 0.7), (0, 0, 1, 0.2)):
            r = b.fuse(v, t, p, m)
            last = 1 / 3
            for l in b.LAMBDAS:
                w = r[f"w_{l}"]
                self.assertTrue(0 <= w <= last)
                g = (1 - w) * (v + t) / 2 + w * p
                self.assertAlmostEqual(r[f"adaptive_{l}"], 2 / (1 / g + 1 / m))
                last = w


class TestHandoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checks, cls.tables = b.sample()

    def test_real_group_coverage(self):
        self.assertEqual(len(self.checks), 9)
        self.assertEqual(len(self.tables["oracle"]), 642)
        self.assertEqual(len(self.tables["per_group"]), 51)
        self.assertEqual(len(self.tables["pair_changes"]), 96)
        for r in self.tables["per_group"]:
            if r["method"] == "adaptive_0":
                self.assertEqual(r["I-AUROC_vs_original_pp"], 0)
                self.assertEqual(r["I-AUPR_vs_original_pp"], 0)
        self.assertTrue(all(r["I-AUROC_pct_sd_pp"] is None for r in self.tables["summary"]))

    def test_mismatch_detection(self):
        ref = self.tables["oracle"]
        for rows in (
            ref[:-1],
            [ref[1], ref[0]] + ref[2:],
            ref + [ref[-1]],
            [dict(ref[0], label="wrong")] + ref[1:],
        ):
            with self.assertRaises(ValueError):
                b.aligned(rows, ref, "negative")

    def test_mock_handoff(self):
        # A roundtrip checks the interface only, never a real A acceptance.
        ref = self.tables["oracle"]
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "mock.csv"
            b.write_table(f, ref)
            self.assertEqual(b.verify_a(f, ref)["max_metric_error_pp"], 0)
            for field, v in [("fixed", 2), ("w_3", 0.6), ("adaptive_1", 0.998)]:
                b.write_table(f, [{**ref[0], field: v}] + ref[1:])
                with self.assertRaises(ValueError):
                    b.verify_a(f, ref)


if __name__ == "__main__":
    unittest.main()
