"""Compare stripe GEMMs against eager BF16, including mixed and all-side tiles."""
import importlib.util
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from amd_optimizer.gemm13 import down_residual, gate_up
from amd_optimizer.layout13 import Projection


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                     "requires a Triton GPU")
class TestStripeGemm(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 3 * 2**30:
            self.skipTest("requires BF16 and space for dense and packed projections")
        self.generator = torch.Generator(device="cuda").manual_seed(130413)

    def sample(self, shape, scale):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                           generator=self.generator).mul_(scale)

    def regular(self, shape):
        w = self.sample(shape, 0.02)
        w.masked_fill_((w.view(torch.int16) & 0x7000) != 0x3000, 0.125)
        return w

    def assert_bits(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(expected.dtype, torch.bfloat16)
        diff = actual.view(torch.int16) != expected.view(torch.int16)
        self.assertEqual(diff.count_nonzero().item(), 0)

    @torch.inference_mode()
    def test_gate_and_up(self):
        gate, up = (self.regular((18944, 3584)) for _ in range(2))
        for case, rows in (("regular", 0), ("mixed", 3), ("all_side", 18944)):
            if case == "mixed":
                # Either matrix can send both rows of a gate/up pair to the side table.
                gate[0, 0] = -0.0
                up[15, 767:769] = -2.0
                up[-1, -1] = 3.0
            elif case == "all_side":
                gate[:, 127] = 0
            op = Projection("gate", gate, up)
            self.assertEqual(op.side_rows, rows)
            for m in (52, 64, 2033):
                with self.subTest(case=case, length=m):
                    x = self.sample((1, m, 3584), 0.125 if case == "regular" else 1.0)
                    expected = F.silu(F.linear(x, gate)) * F.linear(x, up)
                    with patch.object(op, "materialize", side_effect=AssertionError):
                        self.assert_bits(gate_up(x, op), expected)

    @torch.inference_mode()
    def test_down_and_residual(self):
        w = self.regular((3584, 18944))
        for case, rows in (("regular", 0), ("mixed", 8), ("all_side", 3584)):
            if case == "mixed":
                # Straddle the short and long split-K boundaries. Down stores
                # both rows in a decode tile even when just one is exceptional.
                w[0, 0] = -0.0
                w[3, 2111:2113] = -2.0
                w[33, 3839:3841] = 3.0
                w[-1, -1] = 0
            elif case == "all_side":
                w[:, 255] = 0
            op = Projection("down", w)
            self.assertEqual(op.side_rows, rows)
            for m in (52, 64, 2033):
                with self.subTest(case=case, length=m):
                    x = self.sample((1, m, 18944), 0.125 if case == "regular" else 1.0)
                    residual = self.sample((1, m, 3584), 1.0)
                    original = residual.clone()
                    expected = F.linear(x, w) + residual
                    with patch.object(op, "materialize", side_effect=AssertionError):
                        self.assert_bits(down_residual(x, op, residual), expected)
                    self.assert_bits(residual, original)

    @torch.inference_mode()
    def test_rejects_invalid_inputs(self):
        w = torch.full((3584, 18944), 0.02, dtype=torch.bfloat16, device="cuda")
        g = w.T.contiguous()
        for args in (("gate", g), ("gate", g, w.T), ("down", w[:-1]), ("head", w)):
            with self.assertRaises(ValueError):
                Projection(*args)
        gate, down = Projection("gate", g, g), Projection("down", w)
        x, r = w.new_zeros((1, 64, 18944)), w.new_zeros((1, 64, 3584))
        with self.assertRaises(ValueError):
            gate_up(r, down)
        with self.assertRaises(ValueError):
            down_residual(x, gate, r)

        from amd_optimizer import gemm12
        with self.assertRaises(ValueError):
            gemm12.gate_up(r, gate)
        with self.assertRaises(ValueError):
            gemm12.down_residual(x, down, r)

        def invalid(t):
            strided = t.new_empty((1, t.size(2), 64)).transpose(1, 2)
            return (t[0], t[:, :63], t[..., :-1], t.expand(2, -1, -1), strided, t.half(), t.cpu())

        for bad in invalid(r):
            with self.assertRaises(ValueError):
                gate_up(bad, gate)
            with self.assertRaises(ValueError):
                down_residual(x, down, bad)
        for bad in invalid(x):
            with self.assertRaises(ValueError):
                down_residual(bad, down, r)
