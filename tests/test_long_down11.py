import importlib.util
import unittest

import torch

from amd_optimizer.long_down11 import down_residual


class LongDown11Tests(unittest.TestCase):
    @torch.inference_mode()
    def test_fixed_shape_and_device(self):
        x = torch.empty((1, 2033, 18944), device="meta", dtype=torch.bfloat16)
        weight = x.new_empty((3584, 18944))
        residual = x.new_empty((1, 2033, 3584))
        with self.assertRaises(ValueError):
            down_residual(x[:, :-1], weight, residual[:, :-1])
        with self.assertRaises(ValueError):
            down_residual(x, weight, residual)

    @unittest.skipUnless(
        importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
    )
    @torch.inference_mode()
    def test_each_partition_and_last_row(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("requires BF16")
        weight = torch.zeros((3584, 18944), device="cuda", dtype=torch.bfloat16)
        x = weight.new_ones((1, 2033, 18944))
        residual = weight.new_zeros((1, 2033, 3584))
        expected = torch.zeros_like(residual)
        for part in range(4):
            start = part * 3840
            end = start + 3840
            col = 2 * part
            # At one, two half-ulp additions survive together. Separated by
            # a BF16 partition boundary each one rounds back to one.
            weight[col:col + 2, start] = 1
            weight[col:col + 2, start + 32] = 2 ** -8
            weight[col, end - 1] = 2 ** -8
            weight[col + 1, end] = 2 ** -8
            residual[..., col:col + 2] = -1
            expected[..., col] = 2 ** -7

        x[0, -1, -1] = 3
        weight[-1, -1] = 7
        residual[..., -1] = 4
        expected[..., -1] = 11
        expected[0, -1, -1] = 25
        original = residual.clone()
        out = down_residual(x, weight, residual)
        self.assertTrue(torch.equal(out.view(torch.int16), expected.view(torch.int16)))
        self.assertTrue(torch.equal(original.view(torch.int16), residual.view(torch.int16)))
