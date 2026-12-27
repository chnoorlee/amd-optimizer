"""Compare the fused O projection with both v15 and BF16 linear plus residual."""
import importlib.util
import unittest
from unittest.mock import patch

import torch
from torch.nn.functional import linear

from amd_optimizer import attention15, attention17


class TestDispatch17(unittest.TestCase):
    def test_reject_wrong_projection_before_launch(self):
        op = attention15._Projection.__new__(attention15._Projection)
        op.n, op.biases = 4608, (None,) * 3
        for wrong in (None, op):
            with self.assertRaises(ValueError):
                attention17.add_out(None, wrong, None)

    def test_short_geometry(self):
        a, b, warps, stages = attention17.TILE
        self.assertEqual(3584 % b, 0)
        self.assertGreaterEqual(a, max(attention17.SHORT))
        self.assertEqual(attention17.OPTIONS, dict(num_warps=warps, num_stages=stages,
                                                  enable_fp_fusion=False))


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                     "requires a Triton GPU")
class TestAttention17(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 2**30:
            self.skipTest("requires BF16 and room for the reference weights")
        self.generator = torch.Generator(device="cuda").manual_seed(1703)

    def random(self, *shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=self.generator)

    def make_op(self, mixed):
        w = self.random(3584, 3584).mul_(0.02)
        w.masked_fill_((w.view(torch.int16) & 0x7000) != 0x3000, 0.125)
        if mixed:
            w[0, 0], w[19, 73], w[-1, -1] = -0.0, 2.5, -3.
            w[32:48, 85] = 0.
        op = attention15._Projection((w,), ())
        self.assertEqual(bool(op.side_rows), mixed)
        return op, w

    def same(self, actual, expected):
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertTrue(actual.is_contiguous())
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

    @torch.inference_mode()
    def test_fused_rounding_and_exceptions(self):
        for mixed in (False, True):
            op, w = self.make_op(mixed)
            for m in (52, 64):
                with self.subTest(m=m, mixed=mixed):
                    x = self.random(1, m, 3584)
                    r = self.random(1, m, 3584)
                    before = r.clone()
                    ref = r + op.prefill(x)
                    self.same(ref, r + linear(x, w))
                    with patch.object(op, "prefill", side_effect=AssertionError), \
                            patch.object(op, "materialize", side_effect=AssertionError):
                        actual = attention17.add_out(x, op, r)
                    self.same(actual, ref)
                    self.same(r, before)
            self.assertEqual((op.gemm_calls, op.restores, op.calls), (4, 0, 0))

    @torch.inference_mode()
    def test_fallback_and_guards(self):
        op, w = self.make_op(True)
        with patch.object(attention17, "kernel", side_effect=AssertionError):
            for m in (65, 2033):
                x = self.random(1, m, 3584)
                r = self.random(1, m, 3584)
                self.same(attention17.add_out(x, op, r), r + linear(x, w))
            x = self.random(1, 52, 3584)
            odd = self.random(x.numel() + 1)[1:].view_as(x)
            for values, residual in ((x, odd), (odd, x)):
                self.same(attention17.add_out(values, op, residual),
                          residual + linear(values, w))
            for bad in (x[0], x.half(), x.expand(2, -1, -1), x[..., :-1], x[:, :0]):
                with self.assertRaises(ValueError):
                    attention17.add_out(x, op, bad)
                with self.assertRaises(ValueError):
                    attention17.add_out(bad, op, x)
            with torch.enable_grad(), self.assertRaises(RuntimeError):
                attention17.add_out(x, op, x)
