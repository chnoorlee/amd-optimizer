"""Packed LM projection checks, including reserved IDs and out-of-range weights."""
import importlib.util
import unittest

import torch

from amd_optimizer import qwen_head8, qwen_head9 as h


class PackedHeadTests(unittest.TestCase):
    def test_contract(self):
        cpu_weight = torch.empty(1)
        for args in (dict(argmax=False), dict(history=False), dict(exclude=()),
                     dict(tile=(16, 8, 4, 8, 1)), {}):
            with self.assertRaises(ValueError):
                h.make_head(cpu_weight, **args)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "requires Triton GPU")
    def test_lossless_fallback_and_history(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 2400*2**20:
            self.skipTest("requires BF16 and memory for the head and its packed copy")
        w = torch.empty((h.VOCAB, h.WIDTH), device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            # Exercise every 13-bit code across 16 lanes in both sign ranges.
            words = torch.arange(8192, device="cuda", dtype=torch.int32)
            words = 0x3000 | (words & 4095) | ((words >> 12) << 15)
            w.view(-1, 8192).copy_(words.short().view(torch.bfloat16))
            w[9, 12], w[-1, 2], w[15, 3570] = 2.0, 0, -(2**-37)
            op = h.make_head(w)
            ref = qwen_head8.make_head(w, tile=h.TILE, history=True, exclude=(151645, 151643))
            self.assertEqual(op.packed_bytes, 886228992)
            self.assertEqual(int(op.fallback_rows.sum()), 3)
            ids = torch.tensor([[0, 15, 151643, 152063]], device="cuda")
            mask = torch.zeros((1, h.VOCAB), dtype=torch.bool, device="cuda").scatter_(1, ids, True)
            for i in (0, 0, 1):
                x = torch.randn((1, 1, h.WIDTH+i), device="cuda", dtype=w.dtype)[..., i:]
                y, p = op(x, mask)
                z, q = ref(x, mask)
                self.assertTrue(torch.equal(y.view(torch.int16), z.view(torch.int16)))
                self.assertTrue(torch.equal(p, q))
                scores = z[:, 0].float()
                scores[:, [151645, 151643]] = -float("inf")
                self.assertTrue(torch.equal(op.finish(p, scores, ids), scores.argmax(-1)))
            w[0, 0] = 1
            with self.assertRaises(ValueError):
                op._validate()
