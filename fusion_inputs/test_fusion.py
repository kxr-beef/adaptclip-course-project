"""Small CPU tests; no MVTec data, models or predicted arrays required."""
import unittest

import numpy as np

from fixed_fuse import blend, endpoint_check, linear, validate_pair
from plan import build
from pathlib import Path


class Fusion(unittest.TestCase):
    def setUp(self):
        self.zero = {
            "pr_anomalys": np.asarray([0.0, 0.5], dtype=np.float32),
            "pr_masks": np.full((2, 518, 518), 0.25, dtype=np.float32),
            "query_paths": np.array(["query_a", "query_b"]),
        }
        self.few = {
            "pr_anomalys": np.asarray([1.0, 0.25], dtype=np.float32),
            "pr_masks": np.full((2, 518, 518), 0.5, dtype=np.float32),
            "query_paths": self.zero["query_paths"].copy(),
        }

    def test_endpoints(self):
        validate_pair(self.zero, self.few)
        audit = endpoint_check(self.zero,self.few)
        self.assertTrue(all(all(x.values()) for x in audit.values()))

    def test_independent_weights(self):
        v = blend(self.zero, self.few, 0.5, 0.25)
        np.testing.assert_array_equal(v["pr_anomalys"], [0.5, 0.375])
        np.testing.assert_array_equal(v["pr_masks"], 0.3125)

    def test_bad_order_and_weight(self):
        self.few["query_paths"] = self.few["query_paths"][::-1]
        with self.assertRaises(ValueError):
            validate_pair(self.zero, self.few)
        for alpha in (-0.5, 1.5, np.nan, np.inf):
            with self.assertRaises(ValueError):
                linear(self.zero["pr_anomalys"], self.few["pr_anomalys"], alpha)

    def test_plan_repeats_and_reuse(self):
        plan = build(Path(__file__).resolve().parents[1]/"server_baselines")
        self.assertEqual(len(plan["references"]), 32)
        self.assertEqual(len(plan["groups"]),18)
        self.assertEqual(sum(len(g["reference_ids"]) for g in plan["groups"]), 54)
        self.assertEqual(sum(x["reuse"] for x in plan["counts"].values()),9)
        self.assertEqual(plan["pilot"]["reference_ids"],
                         ["screw__137", "screw__125", "screw__292", "screw__207"])
        group=next(g for g in plan["groups"] if (g["category"],g["shot"],g["seed"])==("screw",2,30))
        self.assertEqual(group["reference_ids"],["screw__037","screw__037"])


if __name__=="__main__":
    unittest.main()
