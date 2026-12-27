"""Check each reusable BF16 slice and its consumers against dense weights."""
import importlib.util
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from amd_optimizer import gemm16
from amd_optimizer.decode14 import Projection


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                     "requires a Triton GPU")
class TestReuse16(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 3 * 2**30:
            self.skipTest("requires BF16 and room for dense references and packed weights")
        self.generator = torch.Generator(device="cuda").manual_seed(160413)

    def sample(self, *shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=self.generator)

    def regular(self, rows, width):
        w = self.sample(rows, width).mul_(0.02)
        w.masked_fill_((w.view(torch.int16) & 0x7000) != 0x3000, 0.125)
        return w

    def assert_bits(self, actual, expected):
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(expected.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

    def check_slices(self, op, chunk, *weights):
        rows, width = op.shape
        self.assertEqual(rows % chunk, 0)
        self.assertLess(chunk, rows)
        scratch = weights[0].new_empty(len(weights) * chunk, width)
        for start in range(0, rows, chunk):
            with self.subTest(kind=op.kind, start=start, side_rows=op.side_rows):
                # An unwritten element must fail even on a clean, all-zero sign plane.
                scratch.fill_(torch.nan)
                gemm16._stage(op, scratch, start)
                for tile, dense in zip(scratch.split(chunk), weights, strict=True):
                    self.assert_bits(tile, dense[start:start + chunk])

    @torch.inference_mode()
    def test_gate_up(self):
        gate, up = (self.regular(18944, 3584) for _ in range(2))
        chunk = gemm16.GATE_CHUNK
        for mixed in (False, True):
            if mixed:
                # Exceptions in either projection affect both side tables.
                gate[0, 0] = -0.0
                up[chunk - 1, 255:257] = 2.0
                gate[chunk, 31:33] = -3.0
                up[-1, -1] = -0.0
            op = Projection("gate", gate, up)
            self.assertEqual(op.side_rows, 4 if mixed else 0)
            self.check_slices(op, chunk, gate, up)
            with patch.object(op, "materialize", side_effect=AssertionError):
                for m in (52, 64, 2033):
                    with self.subTest(m=m, mixed=mixed):
                        x = self.sample(1, m, 3584)
                        expected = F.silu(F.linear(x, gate)) * F.linear(x, up)
                        self.assert_bits(gemm16.gate_up(x, op), expected)

    @torch.inference_mode()
    def test_down_residual(self):
        down = self.regular(3584, 18944)
        chunk = gemm16.DOWN_CHUNK
        for mixed in (False, True):
            if mixed:
                down[0, 0] = -0.0
                # Exercise both sides of every long split-K rounding boundary.
                for row, k in zip((3, chunk - 1, chunk, 3581), range(3840, 18944, 3840),
                                  strict=True):
                    down[row, k - 1:k + 1] = -2.0
                down[-1, -1] = 0.0
            op = Projection("down", down)
            self.assertEqual(op.side_rows, 12 if mixed else 0)
            self.check_slices(op, chunk, down)
            with patch.object(op, "materialize", side_effect=AssertionError):
                for m in (52, 64, 2033):
                    with self.subTest(m=m, mixed=mixed):
                        x = self.sample(1, m, 18944)
                        r = self.sample(1, m, 3584)
                        before = r.clone()
                        expected = F.linear(x, down) + r
                        self.assert_bits(gemm16.down_residual(x, op, r), expected)
                        self.assert_bits(r, before)

    @torch.inference_mode()
    def test_validation(self):
        w = torch.full((3584, 18944), 0.02, dtype=torch.bfloat16, device="cuda")
        g = w.T.contiguous()
        gate, down = Projection("gate", g, g), Projection("down", w)
        r = self.sample(1, 2033, 3584)
        x = self.sample(1, 2033, 18944)
        for bad in (r[0], r.half(), r[:, :-1], r[..., :-1], r.expand(2, -1, -1),
                    self.sample(1, 3584, 2033).transpose(1, 2)):
            with self.assertRaises(ValueError):
                gemm16.gate_up(bad, gate)
            with self.assertRaises(ValueError):
                gemm16.down_residual(x, down, bad)
        with self.assertRaises(ValueError):
            gemm16.gate_up(r, down)
        with self.assertRaises(ValueError):
            gemm16.down_residual(x, gate, r)
        with self.assertRaises(ValueError):
            gemm16.down_residual(x[:, :-1], down, r)
        with torch.enable_grad(), self.assertRaises(RuntimeError):
            gemm16.gate_up(r, gate)
        with torch.enable_grad(), self.assertRaises(RuntimeError):
            gemm16.down_residual(x, down, r)
