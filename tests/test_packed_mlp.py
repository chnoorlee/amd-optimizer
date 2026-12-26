"""Bit-level checks of frozen, packed BF16 decode projections."""
import importlib.util
import unittest

import torch

from amd_optimizer import packed_mlp as packed, qwen_gateup, qwen_residual


class PackedMLPTests(unittest.TestCase):
    def test_contract(self):
        cpu_tensor = torch.empty(1)
        with self.assertRaises(ValueError):
            packed.make_gateup(cpu_tensor, cpu_tensor)
        with self.assertRaises(ValueError):
            packed.make_projection(cpu_tensor)
        for invalid in ((True, 1, 8), (1, 1, 4), (1, 3, 16), (4, 2, 32), (1, 1), None):
            with self.subTest(tile=invalid), self.assertRaises(ValueError):
                packed._check_tile(invalid, 3584, 32)
        for tile, k, lanes in ((packed.GATE_TILE, 3584, 32),
                               (packed.DOWN_TILE, 18944, 32),
                               (packed.O_TILE, 3584, 16)):
            self.assertEqual(packed._check_tile(tile, k, lanes), tile)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "requires Triton GPU")
    def test_outputs(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 1200 * 2**20:
            self.skipTest("requires BF16 and memory for weights and packed copies")
        for n, k in ((18944, 3584), (3584, 18944), (3584, 3584)):
            with self.subTest(n=n, k=k):
                self._compare_projection(n, k)

    def _compare_projection(self, n, k):
        pair = n == 18944
        weights = [torch.empty((n, k), device="cuda", dtype=torch.bfloat16)
                   for _ in range(2 if pair else 1)]
        rng = torch.Generator(device="cuda").manual_seed(2026)
        with torch.inference_mode():
            # Permute all codes to vary sign, exponent and mantissa across groups.
            for w in weights:
                code = torch.randperm(8192, generator=rng, device="cuda", dtype=torch.int32)
                bits = 0x3000 | (code & 4095) | ((code >> 12) << 15)
                w.view(-1, 8192).copy_(bits.short().view(torch.bfloat16))
            weights[0][1, 10] = 0.0
            weights[-1][-1, -1] = 2.0
            weights[-1][1, k - 2] = -(2**-37)
            if pair:
                ref = qwen_gateup.make_gateup(*weights)
                op = packed.make_gateup(*weights)
                residual = ()
            else:
                ref = qwen_residual.make_projection(*weights)
                op = packed.make_projection(*weights)
                residual = (torch.randn((1, 1, n), device="cuda", dtype=torch.bfloat16, generator=rng),)
            self.assertEqual(op.packed_bytes, n * k // 8 * 13 * len(weights) + n * 4)
            self.assertEqual(op.fallback_rows.nonzero().flatten().tolist(), [1, n - 1])
            other = op.with_tile((2, 2, 8))
            self.assertIs(other.fallback_rows, op.fallback_rows)
            for offset in (0, 0, 1):
                x = torch.randn((1, k + offset), device="cuda", dtype=torch.bfloat16, generator=rng)
                inputs = (x[:, offset:], *residual)
                y = ref(*inputs).view(torch.int16)
                self.assertTrue(torch.equal(y, op(*inputs).view(torch.int16)))
                self.assertTrue(torch.equal(y, other._decode(*inputs).view(torch.int16)))
            self.assertEqual((op.calls, other.calls), (3, 3))
            with self.assertRaises(ValueError):
                op(x[:, :1], *residual)
            weights[-1][0, 0] = 1.0
            for bound in (op, other):
                with self.assertRaises(ValueError):
                    bound._validate()
