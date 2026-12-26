import importlib.util
import unittest

import torch

from amd_optimizer.qwen_down9 import SUPPORTED, down_residual


class Down9Tests(unittest.TestCase):
    def test_shapes_and_cpu_guard(self):
        self.assertEqual(SUPPORTED, {52, 64, 2033})
        with self.assertRaisesRegex(ValueError, "length"):
            down_residual(torch.empty((1, 53, 18944), device="meta"), None, None)
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, "GPU"):
            down_residual(
                torch.empty((1, 52, 18944), device="meta"),
                torch.empty((3584, 18944), device="meta"),
                torch.empty((1, 52, 3584), device="meta"),
            )

    @unittest.skipUnless(
        importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
    )
    @torch.inference_mode()
    def test_partition_boundaries_rounding_and_last_element(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("requires BF16")
        weight = torch.zeros((3584, 18944), device="cuda", dtype=torch.bfloat16)
        for m in sorted(SUPPORTED):
            with self.subTest(length=m):
                weight.zero_()
                x = weight.new_ones((1, m, 18944))
                residual = weight.new_zeros((1, m, 3584))
                boundary = 3840 if m == 2033 else 2112
                # Half-ULP at one. A further quarter-ULP inside the same
                # partition pushes it up. Across a boundary it is lost.
                weight[:2, 0] = 1
                weight[:2, 1] = 2 ** -8
                weight[0, boundary - 1] = weight[1, boundary] = 2 ** -9
                residual[..., :2] = -1
                weight[-1, -1] = 7
                residual[..., -1] = 4
                expected = torch.zeros_like(residual)
                expected[..., 0] = 2 ** -7
                expected[..., -1] = 11
                out = down_residual(x, weight, residual)
                self.assertTrue(torch.equal(out.view(torch.int16), expected.view(torch.int16)))
                self.assertTrue(torch.all(residual[..., -1] == 4).item())
