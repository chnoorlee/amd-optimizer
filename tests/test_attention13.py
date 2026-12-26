"""Verify packed Q/K/V and O against the original projection arithmetic."""
import importlib.util
import unittest

import torch
from torch import nn
from torch.nn.functional import linear

from amd_optimizer.attention13 import BM, SIZES, convert
from amd_optimizer.qwen_qkv import make_qkv
from amd_optimizer.qwen_residual import make_projection


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                     "requires a Triton GPU")
class TestPackedAttention(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 2**30:
            self.skipTest("requires BF16 and room for both projection sets")
        self.generator = torch.Generator(device="cuda").manual_seed(1353)

    def random(self, shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=self.generator)

    def layer(self, mixed):
        attn = nn.Module().eval()
        for name, size in zip("qkvo", (*SIZES, 3584), strict=True):
            proj = nn.Linear(3584, size, bias=name != "o", device="meta").eval()
            w = self.random((size, 3584)).mul_(0.02)
            w.masked_fill_((w.view(torch.int16) & 0x7000) != 0x3000, 0.125)
            if mixed:
                w[0, 0] = -0.0
                w[-1, -1] = 2.5
            proj.weight = nn.Parameter(w, requires_grad=False)
            if name != "o":
                proj.bias = nn.Parameter(self.random((size,)), requires_grad=False)
            setattr(attn, name + "_proj", proj)
        return attn

    def bits(self, a, b):
        self.assertEqual(a.dtype, torch.bfloat16)
        self.assertEqual(b.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)))

    @torch.inference_mode()
    def test_decode_prefill_and_round_trip(self):
        for mixed in (False, True):
            attn = self.layer(mixed)
            modules = (attn.q_proj, attn.k_proj, attn.v_proj)
            weights = tuple(m.weight for m in modules)
            biases = tuple(m.bias for m in modules)
            ow = attn.o_proj.weight
            qkv_ref = make_qkv(*weights, *biases)
            out_ref = make_projection(ow)
            joint, out = convert(attn)
            self.assertEqual((joint.checked, out.checked), (3, 1))
            self.assertTrue(all(m.weight.numel() == 0 for m in (*modules, attn.o_proj)))
            for op in joint, out:
                self.assertEqual(op.side_rows, 2 * BM * op.checked if mixed else 0)
                self.assertLess(op.packed_bytes, op.checked_bytes)
            self.bits(joint.materialize(), torch.cat(weights))
            self.bits(out.materialize(), ow)
            for offset in (0, 0, 1):
                x = self.random((1, 3584 + offset))[:, offset:]
                r = self.random((1, 1, 3584))
                original = r.clone()
                for a, b in zip(joint(x), qkv_ref(x), strict=True):
                    self.bits(a, b)
                self.bits(out(x, r), out_ref(x, r))
                self.bits(r, original)
            self.assertEqual((joint.calls, out.calls), (3, 3))
            self.assertEqual((joint.restores, out.restores), (0, 0))
            for n in (52, 64, 2033):
                x = self.random((1, n, 3584))
                for y, w, b in zip(joint.prefill(x), weights, biases, strict=True):
                    self.bits(y, linear(x, w, b))
                self.bits(out.prefill(x), linear(x, ow))
            self.assertEqual((joint.restores, out.restores), (3, 3))
            self.assertEqual((joint.calls, out.calls), (3, 3))

    @torch.inference_mode()
    def test_bad_inputs(self):
        attn = self.layer(False)
        original = attn.v_proj.bias
        attn.v_proj.bias = None
        with self.assertRaises(ValueError):
            convert(attn)
        self.assertEqual(attn.q_proj.weight.shape, (3584, 3584))
        attn.v_proj.bias = original
        joint, out = convert(attn)
        x = self.random((1, 3584))
        with self.assertRaises(ValueError):
            out(x)
        with self.assertRaises(ValueError):
            joint(x, x)
        for bad in (x[None], x.half(), x.expand(2, -1), x.cpu(), x[:, :-1]):
            with self.assertRaises(ValueError):
                joint(bad)
        with self.assertRaises(ValueError):
            joint.prefill(x)
        with self.assertRaises(ValueError):
            out.prefill(x[None].expand(2, -1, -1))
        with self.assertRaises(ValueError):
            convert(attn)
