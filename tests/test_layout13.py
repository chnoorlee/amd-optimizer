"""Validate the physical MMA layout independently of the Triton unpacker."""
import importlib.util
import unittest

import torch

from amd_optimizer import layout13, single11


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                     "requires a GPU and Triton")
class Layout13Tests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 1600 * 2**20:
            self.skipTest("requires BF16 and memory for both projection formats")

    @torch.inference_mode()
    def test_layout_and_side_table(self):
        n, k = 3584, 18944
        gen = torch.Generator(device="cuda").manual_seed(13)
        raw = torch.randint(0, 8192, (n, k), device="cuda", dtype=torch.int16, generator=gen)
        raw = 0x3000 | (raw & 4095) | ((raw & 4096) << 3)
        raw[5, :4] = torch.tensor([0, -32768, 0x7F80, 0x7FC3], dtype=torch.int16)
        proj = layout13.Projection("down", raw.view(torch.bfloat16))
        table, planes, tails, side = proj.args
        self.assertEqual(proj.side_rows, 2)
        self.assertEqual(side[4:6].tolist(), [1, 2])
        self.assertTrue(torch.equal(table.view(torch.int16), raw[4:6]))
        self.assertTrue(torch.equal(proj.materialize().view(torch.int16), raw))
        self.assertEqual(planes.dtype, torch.uint16)
        self.assertEqual(tails.dtype, torch.uint8)
        for row, group in [(0, 0), (n - 1, k // 256 - 1)]:
            stripes = raw.view(n, -1, 8, 32)[row, group].tolist()
            expected = [0] * 32
            for h in range(2):
                for j in range(3):
                    base = stripes[4 * h + j]
                    tail = stripes[4 * h + 3]
                    words = [(a & 0x8FFF) | (((b >> (3 * j)) & 7) << 12)
                             for a, b in zip(base, tail, strict=True)]
                    actual = planes.view(-1, n, 3, 32)[2 * group + h, row, j]
                    self.assertEqual(actual.tolist(), words)
                for i, b in enumerate(stripes[4 * h + 3]):
                    expected[i] |= (((b >> 9) & 7) | ((b >> 12) & 8)) << (4 * h)
            self.assertEqual(tails.view(-1, n, 32)[group, row].tolist(), expected)
        with self.assertRaises(ValueError):
            proj.materialize(1)

    @torch.inference_mode()
    def test_matches_single11(self):
        gen = torch.Generator(device="cuda").manual_seed(5)

        def sample(shape):
            return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=gen) * 0.01

        for kind in ("gate", "down"):
            with self.subTest(kind=kind):
                shape, count, *_ = single11._LAYOUT[kind]
                weights = [sample(shape) for _ in range(count)]
                for w in weights:
                    w.masked_fill_((w.view(torch.int16) & 0x7000) != 0x3000, 0.125)
                weights[0][0, -1] = 2.0
                if kind == "gate":
                    weights[1][-1, 0] = -0.0
                ref = single11.Projection(kind, *weights)
                proj = layout13.Projection(kind, *weights)
                self.assertEqual(proj.packed_bytes, ref.packed_bytes)
                self.assertEqual(proj.side_rows, 2)
                self.assertTrue(torch.equal(proj.args[-1], ref.args[-1]))
                for i, weight in enumerate(weights):
                    self.assertTrue(torch.equal(proj.materialize(i).view(torch.int16),
                                                weight.view(torch.int16)))
                for _ in range(2):
                    inputs = [sample((1, shape[1]))]
                    if kind == "down":
                        inputs.append(sample((1, 1, 3584)))
                    self.assertTrue(torch.equal(proj._decode(*inputs).view(torch.int16),
                                                ref._decode(*inputs).view(torch.int16)))
                self.assertEqual(proj.calls, 2)
