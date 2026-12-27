"""Check all four packed prefill projections against native BF16 linear."""
import importlib.util
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn.functional import linear

from amd_optimizer.attention15 import SIZES, convert


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                     "requires a Triton GPU")
class TestAttention15(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 2**30:
            self.skipTest("requires BF16 and room for both projection sets")
        self.generator = torch.Generator(device="cuda").manual_seed(1553)

    def random(self, *shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=self.generator)

    def layer(self, mixed):
        attn = nn.Module().eval()
        refs = []
        for name, n in zip("qkvo", (*SIZES, 3584), strict=True):
            proj = nn.Linear(3584, n, bias=name != "o", device="meta").eval()
            weight = self.random(n, 3584).mul_(0.02)
            weight.masked_fill_((weight.view(torch.int16) & 0x7000) != 0x3000, 0.125)
            if mixed:
                weight[0, 0] = -0.0
                weight[-1, -1] = 2.5
                weight[33, 73] = -3.0
                weight[64:128, 85] = 0.0
            proj.weight = nn.Parameter(weight, requires_grad=False)
            if name != "o":
                proj.bias = nn.Parameter(self.random(n), requires_grad=False)
            refs.append((weight, proj.bias))
            setattr(attn, name + "_proj", proj)
        return convert(attn), refs

    def compare(self, ops, refs, x):
        qkv, out = ops
        actual = (*qkv.prefill(x), out.prefill(x))
        for y, (w, b) in zip(actual, refs, strict=True):
            expected = linear(x, w, b)
            self.assertEqual(y.dtype, torch.bfloat16)
            self.assertTrue(y.is_contiguous())
            self.assertTrue(torch.equal(y.view(torch.int16), expected.view(torch.int16)))

    @torch.inference_mode()
    def test_no_restore(self):
        for mixed in (False, True):
            ops, refs = self.layer(mixed)
            with patch.object(type(ops[0]), "materialize", side_effect=AssertionError):
                for length in (52, 64, 2033):
                    with self.subTest(mixed=mixed, length=length):
                        self.compare(ops, refs, self.random(1, length, 3584))
            for op in ops:
                self.assertEqual((op.gemm_calls, op.restores, op.calls), (3, 0, 0))
                self.assertEqual(bool(op.side_rows), mixed)
                self.assertLess(op.packed_bytes, op.checked_bytes)

    @torch.inference_mode()
    def test_fallback_and_validation(self):
        ops, refs = self.layer(True)
        self.compare(ops, refs, self.random(1, 65, 3584))
        for op in ops:
            self.assertEqual((op.gemm_calls, op.restores), (0, 1))
            x = self.random(1, 52, 3584)
            for bad in (x[0], x.half(), x.expand(2, -1, -1), x[..., :-1], x[:, :0]):
                with self.assertRaises(ValueError):
                    op.prefill(bad)
            with torch.enable_grad(), self.assertRaises(RuntimeError):
                op.prefill(x)
