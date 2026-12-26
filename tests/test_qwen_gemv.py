import importlib.util
import unittest

import torch

from amd_optimizer.qwen_gemv import _TILES, _config, make_gemv


class GEMVTests(unittest.TestCase):
    def test_unsupported_shapes_and_cpu(self):
        with self.assertRaisesRegex(ValueError, "GPU"):
            make_gemv(torch.zeros(1, 1, dtype=torch.bfloat16))
        for n, k in [(3584.0, 3584), (3584, 512), (512, 512)]:
            with self.assertRaises(ValueError):
                _config(n, k)

    def test_no_partial_tiles(self):
        for n, k in _TILES:
            config, _ = _config(n, k)
            self.assertEqual(n % config["BM"], 0)
            self.assertEqual(k % (config["S"] * 8), 0)


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class GEMVGPUTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")

    @torch.inference_mode()
    def test_reduction_order_and_cached_launch(self):
        for n, k in _TILES:
            with self.subTest(n=n, k=k):
                s = 16 if n == k else 32
                w = torch.zeros((n, k), device="cuda", dtype=torch.bfloat16)
                # Lose the 1 in a lane before cancellation, retain the 1 in
                # a different lane, and exercise the highest row and column.
                w[0, 0], w[0, s], w[0, 2 * s] = 2**30, 1, -(2**30)
                w[1, 0], w[1, 1], w[1, s] = 2**30, 1, -(2**30)
                w[2, 0], w[2, 1], w[2, s // 2] = 2**30, 1, -(2**30)
                w[-1, -1] = 3
                expected = torch.zeros((1, n), device="cuda", dtype=torch.bfloat16)
                expected[0, 1:3], expected[0, -1] = 1, 3
                op = make_gemv(w)
                for shift in (0, 0, 1):
                    x = torch.ones((1, k + shift), device="cuda", dtype=torch.bfloat16)
                    actual = op(x[:, shift:])
                    self.assertTrue(
                        torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                    )
                self.assertEqual(op.calls, 3)

    def test_bad_input_and_changed_weight(self):
        w = torch.zeros((512, 3584), device="cuda", dtype=torch.bfloat16)
        op = make_gemv(w)
        x = w[:1]
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            op(x)
        with torch.inference_mode():
            for bad in (x.float(), x[0], w[:2], x[:, :10], x.cpu()):
                with self.assertRaises(ValueError):
                    op(bad)
            w.transpose_(0, 1)
            with self.assertRaisesRegex(ValueError, "unchanged"):
                op._validate()
        self.assertEqual(op.calls, 0)
