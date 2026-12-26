import unittest

import torch

from amd_optimizer import optimize
from amd_optimizer.api import choose
from amd_optimizer.model import AddNorm


class SelectionTests(unittest.TestCase):
    def test_rejects_inaccurate_or_marginal_replacements(self):
        values = {
            "native": {"valid": True, "median_us": 10.0},
            "compile": {"valid": True, "median_us": 9.8},
            "fused": {"valid": False, "median_us": 5.0},
        }
        self.assertEqual(choose(values, 0.03), "native")
        values["compile"]["median_us"] = 7.0
        self.assertEqual(choose(values, 0.03), "compile")
        values["fused"]["valid"] = True
        self.assertEqual(choose(values, 0.03), "fused")
        values["native"]["valid"] = False
        with self.assertRaises(RuntimeError):
            choose(values, 0.03)

    def test_no_training_or_cpu_fallback(self):
        model = AddNorm(13)
        inputs = (torch.ones(4, 13), torch.zeros(4, 13))
        with self.assertRaisesRegex(ValueError, "eval mode"):
            optimize(model, inputs)
        with self.assertRaisesRegex(ValueError, "GPU"):
            optimize(model.eval(), inputs)
        with self.assertRaisesRegex(ValueError, "budget"):
            optimize(model.eval(), inputs, budget=0)
