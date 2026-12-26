"""Check short and long prefill paths, including tails and the shape fallback."""

import importlib.util
import unittest
from unittest.mock import patch

import torch

from amd_optimizer import qwen_prefill9 as gate


class TestPrefill(unittest.TestCase):
    def test_shapes_and_guard(self):
        for m in gate.SUPPORTED:
            a, b, c, d, _, _, _ = gate.config(m)
            self.assertEqual(18944 % b, 0)
            self.assertEqual(3584 % (c * d), 0)
            self.assertLessEqual(m, ((m + a - 1) // a) * a)
        with self.assertRaisesRegex(ValueError, "length"):
            gate.config(55)
        with self.assertRaisesRegex(ValueError, "GPU"):
            gate.gate_up(torch.empty(1, 52, 3584, device="meta"), None, None)

    def test_only_supported_lengths_and_long_down_is_opt_in(self):
        with patch.object(gate, "gate_up", return_value=torch.ones(1)), patch(
            "amd_optimizer.qwen_down9.down_residual", return_value=torch.ones(1)
        ), patch("torch.nn.functional.linear", return_value=torch.zeros(1)):
            for force in (False, True):
                plan = gate.Prefill(["down9", "force_long"] if force else ["down9"])
                for m in (52, 64, 65, 2033):
                    plan(torch.empty(1, m, 1), None, None, None, torch.zeros(1), torch.mul)
                self.assertEqual((plan.calls, plan.down_calls), (3, 3 if force else 2))

    @unittest.skipUnless(importlib.util.find_spec("triton") and torch.cuda.is_available(),
                         "requires Triton GPU")
    @torch.inference_mode()
    def test_first_last_and_padded_rows(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("requires BF16")
        g = torch.zeros(18944, 3584, dtype=torch.bfloat16, device="cuda")
        u = torch.zeros_like(g)
        g[0, 0], g[-1, -1], u[0, -1], u[-1, 0] = -2, 1, 3, 2
        for m in sorted(gate.SUPPORTED):
            x = g.new_ones((1, m, 3584))
            x[:, -1, 0] = -1
            expected = torch.nn.functional.silu(x @ g.T) * (x @ u.T)
            y = gate.gate_up(x, g, u)
            self.assertTrue(torch.equal(y.view(torch.int16), expected.view(torch.int16)))
