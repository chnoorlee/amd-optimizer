"""Bitwise storage and decode checks for the single-copy BF16 path."""
import importlib.util
import unittest

import torch

from amd_optimizer.single11 import Projection, _capture


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                     "requires a Triton GPU")
class TestSingleCopy(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 1200 * 2**20:
            self.skipTest("requires BF16 and memory for a pair of projections")

    @torch.inference_mode()
    def test_down_regular_and_exceptional_tiles(self):
        n, k = 3584, 18944
        weight = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
        bits = weight.view(torch.int16)
        # Cover every representable payload, including both endpoints and signs.
        codes = torch.arange(8192, device="cuda", dtype=torch.int32)
        bits.view(-1, 8192).copy_((0x3000 | (codes & 4095) | ((codes >> 12) << 15)).short())
        regular = Projection("down", weight)
        self.assertEqual(regular.side_rows, 0)
        self.assertEqual(regular.packed_bytes, n * k // 8 * 13 + n * 4 + 2)
        self.assertTrue(torch.equal(regular.materialize().view(torch.int16), bits))

        # One exception on either side of a two-row tile retains both rows.
        # Compare raw bits because floating comparisons lose -0 and NaN payloads.
        bits[0, :5] = bits.new_tensor([0, -32768, 0x7F80, -128, 0x7FC3])
        bits[5, k // 2] = 0x2FFF
        bits[-1, -1] = 0x4000
        packed = Projection("down", weight)
        self.assertEqual(packed.side_rows, 6)
        self.assertEqual(packed.packed_bytes, n * k // 8 * 13 + n * 4 + 6 * k * 2)
        expected = [0] * n
        for offset, row in enumerate((0, 1, 4, 5, n - 2, n - 1), start=1):
            expected[row] = offset
        self.assertEqual(packed.args[-1].tolist(), expected)
        saved = bits.clone()
        weight.zero_()
        self.assertTrue(torch.equal(packed.materialize().view(torch.int16), saved))

    @torch.inference_mode()
    def test_gate_union_and_head_tile_offsets(self):
        gate = torch.full((18944, 3584), 0.25, device="cuda", dtype=torch.bfloat16)
        up = torch.full_like(gate, -0.5)
        gate[0, -1] = 2.0
        up[-1, 0] = -0.0
        packed = Projection("gate", gate, up)
        self.assertEqual(packed.side_rows, 2)
        self.assertEqual(packed.args[-1].nonzero().flatten().tolist(), [0, 18943])
        for slot, original in enumerate((gate, up)):
            self.assertTrue(torch.equal(packed.materialize(slot).view(torch.int16),
                                        original.view(torch.int16)))
        # A small sample suffices to exercise 8-row head tiles at both edges.
        head = gate.new_full((32, 256), 0.125)
        head[7, 0] = 0.0
        head[-1, -1] = 2.0
        args, count = _capture((head,), 16, 8)
        self.assertEqual(count, 16)
        self.assertEqual(args[-1].tolist(), [*range(1, 9), *([0] * 16), *range(9, 17)])
        self.assertTrue(torch.equal(args[0], torch.cat([head[:8], head[-8:]])))

    @torch.inference_mode()
    def test_down_decode_and_input_contract(self):
        weight = torch.full((3584, 18944), 0.125, device="cuda", dtype=torch.bfloat16)
        weight[0, -1], weight[3, -1], weight[-1, -1] = -2.0, 0.0, 4.0
        for kind, w in (("gate", weight), ("down", weight.t()), ("down", weight.half())):
            with self.assertRaises(ValueError):
                Projection(kind, w)
        packed = Projection("down", weight)
        with self.assertRaises(ValueError):
            packed.materialize(1)
        token = weight.new_zeros((1, 18944))
        token[0, -1] = 1
        residual = weight.new_full((1, 1, 3584), 0.25)
        for args in ((token,), (token, residual.half()), (token[:, :1], residual)):
            with self.assertRaises(ValueError):
                packed._decode(*args)
        self.assertEqual(packed.calls, 0)
        expected = residual + weight[:, -1]
        for _ in range(2):
            self.assertTrue(torch.equal(packed._decode(token, residual), expected))
        self.assertEqual(packed.calls, 2)
