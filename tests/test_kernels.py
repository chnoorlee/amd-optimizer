import importlib.util
import math
import unittest

import torch

from amd_optimizer.kernels import Config, candidates, fused, reference


class KernelTests(unittest.TestCase):
    def test_reference_rounds_sum_before_accumulating(self):
        for dtype, large in ((torch.float16, 2048), (torch.bfloat16, 256)):
            with self.subTest(dtype=dtype):
                x = torch.tensor([[large, 0], [1, 1]], dtype=dtype)
                residual = torch.tensor([[1, large], [-1, -1]], dtype=dtype)
                weight = torch.tensor([1, -2], dtype=dtype)
                y, summed = reference(x, residual, weight, 1e-6)
                torch.testing.assert_close(
                    summed, torch.tensor([[large, large], [0, 0]], dtype=dtype)
                )
                torch.testing.assert_close(y, torch.tensor([[1, -2], [0, 0]], dtype=dtype))

    def test_reference_uses_last_dimension(self):
        x = torch.tensor([[[3, 4], [0, 0]]], dtype=torch.float16)
        weight = torch.tensor([1, 2], dtype=x.dtype)
        y, _ = reference(x, torch.zeros_like(x), weight, 0.5)
        expected = torch.tensor([[[3 / math.sqrt(13), 8 / math.sqrt(13)], [0, 0]]], dtype=x.dtype)
        torch.testing.assert_close(y, expected)

    def test_candidate_space_tracks_wave_size_and_tile_budget(self):
        wave32 = candidates(4096, "rocm", 32)
        wave64 = candidates(4096, "rocm", 64)
        self.assertEqual(wave32, candidates(4096, "cuda", 32))
        self.assertNotEqual(set(wave32), set(wave64))
        for options in (wave32, wave64):
            self.assertGreaterEqual(len(options), 6)
            self.assertEqual(len(options), len({c.key() for c in options}))
        for width in (1, 127, 1025, 4097, 16384):
            options = candidates(width, "rocm", 64)
            self.assertTrue(options)
            for config in options:
                self.assertLessEqual(
                    config.rows_per_program * (1 << (width - 1).bit_length()), 16384
                )

    def test_invalid_candidates(self):
        for args in ((0, "cuda", 32), (16385, "rocm", 64), (1, "cpu", 32), (1, "cuda", 64)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                candidates(*args)
        for args in ((0, 2), (2, 3), (True, 2)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Config(*args)

    def test_fused_rejects_invalid_inputs_before_launch(self):
        x = torch.ones(2, 2, dtype=torch.float16)
        weight = torch.ones(2, dtype=x.dtype)
        cfg = Config(1, 4)
        for eps in (0, -0.1, 1e-60, 1e60, math.nan, math.inf):
            with self.subTest(eps=eps), self.assertRaisesRegex(ValueError, "eps"):
                fused(x, x, weight, eps, cfg)
        with self.assertRaisesRegex(ValueError, "shape"):
            fused(x, x, weight[:1], 1e-6, cfg)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            fused(x.T, x, weight, 1e-6, cfg)
        with self.assertRaisesRegex(TypeError, "dtype"):
            fused(x, x.float(), weight, 1e-6, cfg)
        with self.assertRaisesRegex(ValueError, "GPU"):
            fused(x, x, weight, 1e-6, cfg)
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            fused(x, x, weight.requires_grad_(), 1e-6, cfg)


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class GPUKernelTests(unittest.TestCase):
    @torch.inference_mode()
    def check_dtype(self, dtype):
        rng = torch.Generator(device="cuda").manual_seed(128)

        def randn(shape):
            return torch.randn(shape, generator=rng, device="cuda", dtype=dtype)

        for shape, config in (
            ((1, 5, 127), Config(4, 2)),
            ((6, 4096), Config(1, 4)),
            ((0, 127), Config(1, 2)),
        ):
            with self.subTest(shape=shape):
                x, residual, weight = randn(shape), randn(shape), randn((shape[-1],))
                if x.numel():
                    residual.reshape(-1, shape[-1])[0] = -x.reshape(-1, shape[-1])[0]
                expected, expected_sum = reference(x, residual, weight, 1e-6)
                actual, summed = fused(x, residual, weight, 1e-6, config)
                torch.testing.assert_close(summed, expected_sum, rtol=0, atol=0)
                tol = 2e-3 if dtype == torch.float16 else 1e-2
                torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

    def test_fp16(self):
        self.check_dtype(torch.float16)

    def test_bf16(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")
        self.check_dtype(torch.bfloat16)
