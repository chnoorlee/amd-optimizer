"""Negative controls for the published evidence. No GPU or model required."""

import copy
import unittest
from unittest.mock import patch

from packed import verify as packed
from prefill import verify as base


class EvidenceTests(unittest.TestCase):
    def test_timing_cannot_be_replaced_by_a_claim(self):
        data = packed.read("main_24a.json")
        case = data["cases"][0]
        base.timing(case, data, 52, 0)
        changes = [
            (("meets_60",), not case["meets_60"]),
            (("timing", "median_gain_pct"), 99.99),
            (("samples", 0, "custom", "matched"), False),
            (("samples", 0, "native", "total_ms"), 0.0),
        ]
        for path, value in changes:
            with self.subTest(path=path):
                clone = copy.deepcopy(case)
                item = clone
                for key in path[:-1]:
                    item = item[key]
                item[path[-1]] = value
                with self.assertRaises(ValueError):
                    base.timing(clone, data, 52, 0)

    def test_raw_logits_and_token_ids(self):
        data = packed.read("main_stock24.json")
        case = data["cases"][0]
        stock = {}
        base.exact(case, data, 52, stock)
        for key in ("logits", "tokens"):
            clone = copy.deepcopy(case)
            if key == "tokens":
                clone["custom"]["ids"][0] += 1
            else:
                clone["logits_sha256"] = ["0" * 64] * 2
            with self.subTest(key=key), self.assertRaises(ValueError):
                base.exact(clone, data, 52, stock)

    def test_incomplete_and_replayed_traces(self):
        data = packed.read("ablation_profile.json")
        stock = {}
        ref = packed.read("main_stock24.json")
        for case in ref["cases"]:
            base.exact(case, ref, base.TASKS[case["task"]][0], stock)
        base.profile(data, stock)
        for key in ("missing", "graph"):
            clone = copy.deepcopy(data)
            row = clone["cases"][1]
            if key == "missing":
                row["kernels"]["_packed_project"] -= 1
            else:
                row["runtime"]["cudaGraphLaunch"] = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                base.profile(clone, stock)

    def test_fresh_samples_cannot_be_copied(self):
        path = "main_inc24.json"
        original = packed.read(path)
        with patch.object(packed, "read", return_value=copy.deepcopy(original)):
            with self.assertRaisesRegex(ValueError, "copied samples"):
                packed.verify_fresh([(path, original)])

    def test_tuning_time(self):
        data = packed.read("tune.json")
        data["results"][0]["median_us"]["original"] = 1.0
        with patch.object(packed, "read", return_value=data), self.assertRaises(ValueError):
            packed.tune(packed.sources()["packed_mlp.py"])


if __name__ == "__main__":
    unittest.main()
