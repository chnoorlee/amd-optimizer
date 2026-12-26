import importlib.util
import unittest

import torch
from torch.nn import functional as F

from amd_optimizer.qwen_gateup import _DEFAULT, _TILES, _config, make_gateup


class GateUpTests(unittest.TestCase):
    def test_cpu_and_invalid_tile(self):
        w = torch.empty(1, dtype=torch.bfloat16)
        for weights in ((w, w), (w, None), (None, w)):
            with self.assertRaisesRegex(ValueError, "GPU"):
                make_gateup(*weights)
        with self.assertRaisesRegex(ValueError, "tile"):
            _config((3, 1, 8))

    def test_full_tiles_only(self):
        self.assertIn(_DEFAULT, _TILES)
        self.assertEqual(len(_TILES), len(set(_TILES)))
        for tile in _TILES:
            constants, options = _config(tile)
            self.assertEqual(18944 % constants["BM"], 0)
            self.assertEqual(3584 % (32 * constants["UNROLL"]), 0)
            self.assertFalse(options["enable_fp_fusion"])


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class GateUpGPUTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")

    @torch.inference_mode()
    def test_order_rounding_and_cached_launch(self):
        g = torch.zeros((18944, 3584), dtype=torch.bfloat16, device="cuda")
        u = torch.zeros_like(g)
        # Row 0 loses a unit in lane 0. Rows 1 and 2 retain it through cancellation.
        g[0, 0], g[0, 32], g[0, 64] = 2**30, 1, -(2**30)
        g[1, 0], g[1, 1], g[1, 32] = 2**30, 1, -(2**30)
        g[2, 0], g[2, 1], g[2, 16] = 2**30, 1, -(2**30)
        u[:3, 0] = 3
        # Use representable BF16 operands whose sums need BF16 rounding.
        g[3, 0], g[3, 1], u[3, 1] = 1, 2**-8, 3
        u[4, 0], u[4, 1], g[4, 1] = 1, 2**-8, -1
        g[-1, -1], u[-1, -1] = -3, 2
        expected_gate = torch.zeros((1, 18944), device="cuda", dtype=torch.bfloat16)
        expected_up = torch.zeros_like(expected_gate)
        expected_gate[0, 1:4], expected_gate[0, 4], expected_gate[0, -1] = 1, -1, -3
        expected_up[0, :4], expected_up[0, 4], expected_up[0, -1] = 3, 1, 2
        expected = F.silu(expected_gate) * expected_up
        op = make_gateup(g, u)
        for shift in (0, 0, 1):
            x = torch.ones((1, 3584 + shift), device="cuda", dtype=torch.bfloat16)
            actual = op(x[:, shift:])
            self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
        self.assertEqual(op.calls, 3)

    def test_bad_input_and_rebound_weight(self):
        w = torch.empty((18944, 3584), dtype=torch.bfloat16, device="cuda")
        with self.assertRaisesRegex(ValueError, "unchanged"):
            make_gateup(w, w.T)
        op = make_gateup(w, w)
        x = w[:1]
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            op(x)
        with torch.inference_mode():
            for bad in (x.float(), x[0], w[:2], x[:, :10], x.cpu()):
                with self.assertRaises(ValueError):
                    op(bad)
            w.transpose_(0, 1)
            with self.assertRaisesRegex(ValueError, "unchanged"):
                op._validate()
        self.assertEqual(op.calls, 0)
