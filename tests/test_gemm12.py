"""Compare register-unpacked GEMMs to native BF16 at all three tested lengths."""
import importlib.util
import unittest

import torch
from torch.nn import functional as F

from amd_optimizer.gemm12 import down_residual, gate_up
from amd_optimizer.single11 import Projection


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                     "requires a Triton GPU")
class TestDirectGemm(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 3 * 2**30:
            self.skipTest("requires BF16 and space for packed and dense projections")
        self.generator = torch.Generator(device="cuda").manual_seed(120312)

    def random(self, shape, scale):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda",
                           generator=self.generator).mul_(scale)

    def weight(self, shape, case):
        w = self.random(shape, 0.02)
        if case != "random":
            # BF16 randn produces exact zeros. Keep those only in the random
            # case so other trials exercise the packed path throughout.
            w.masked_fill_((w.view(torch.int16) & 0x7000) != 0x3000, 0.125)
        return w

    def assert_bits(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual((actual.view(torch.int16) != expected.view(torch.int16)).sum().item(), 0)

    @torch.inference_mode()
    def test_gate_up(self):
        for case, scale in (("random", 0.02), ("regular", 0.125), ("mixed", 1.0)):
            g, u = (self.weight((18944, 3584), case) for _ in range(2))
            if case == "mixed":
                g[0, 0] = 0
                u[31, 767] = -2.0
                u[-1, -1] = -0.0
            op = Projection("gate", g, u)
            if case != "random":
                self.assertEqual(op.side_rows, 3 if case == "mixed" else 0)
            for m in (52, 64, 2033):
                with self.subTest(case=case, m=m):
                    x = self.random((1, m, 3584), scale)
                    expected = F.silu(F.linear(x, g)) * F.linear(x, u)
                    self.assert_bits(gate_up(x, op), expected)

    @torch.inference_mode()
    def test_down_residual(self):
        for case, scale in (("random", 0.02), ("regular", 0.125), ("mixed", 1.0)):
            w = self.weight((3584, 18944), case)
            if case == "mixed":
                w[0, 0] = 0
                w[3, 2111:2113] = -2.0
                w[33, 3839:3841] = 3.0
                w[-1, -1] = -0.0
            op = Projection("down", w)
            if case != "random":
                self.assertEqual(op.side_rows, 8 if case == "mixed" else 0)
            for m in (52, 64, 2033):
                with self.subTest(case=case, m=m):
                    x = self.random((1, m, 18944), scale)
                    residual = self.random((1, m, 3584), scale)
                    original = residual.clone()
                    expected = residual + F.linear(x, w)
                    self.assert_bits(down_residual(x, op, residual), expected)
                    self.assert_bits(residual, original)

    @torch.inference_mode()
    def test_input_contract(self):
        w = torch.full((3584, 18944), 0.02, device="cuda", dtype=torch.bfloat16)
        op = Projection("down", w)
        x = w.new_empty((1, 64, 18944))
        r = w.new_empty((1, 64, 3584))
        with self.assertRaises(ValueError):
            gate_up(r, op)
        with self.assertRaises(ValueError):
            down_residual(x, w, r)
        for bad in (x.half(), x[:, :63], x[..., :-1], x.cpu(), x.expand(2, -1, -1)):
            with self.assertRaises(ValueError):
                down_residual(bad, op, r)
        for bad in (r.float(), r.cpu(), r[:, :63], r.new_empty((1, 3584, 64)).transpose(1, 2)):
            with self.assertRaises(ValueError):
                down_residual(x, op, bad)
