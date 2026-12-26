import importlib.util
import unittest

import torch

from amd_optimizer.softmax import (
    Config,
    TritonSoftmax,
    _grid,
    candidates,
    offline_compile,
    softmax,
)


class SoftmaxTests(unittest.TestCase):
    def test_wave_size_and_tile_limit(self):
        self.assertNotEqual(candidates(4096, "rocm", 64), candidates(4096, "rocm", 32))
        for backend, wave in (("rocm", 64), ("rocm", 32), ("cuda", 32)):
            for width in (1, 13, 1536, 4093, 8193, 16384):
                options = candidates(width, backend, wave)
                self.assertTrue(options)
                self.assertEqual(len(options), len({cfg.key() for cfg in options}))
                self.assertEqual(len(options), len({cfg.features() for cfg in options}))
                for cfg in options:
                    padded = 1 << (width - 1).bit_length()
                    self.assertLessEqual(padded * cfg.rows_per_program, 16384)

    def test_large_batches_use_a_second_grid_dimension(self):
        for n, rows in ((9, 4), (2**22 + 1, 1), (2**33 + 7, 2)):
            x, y = _grid(n, rows)
            self.assertGreaterEqual(x * y * rows, n)
            self.assertLess((x - 1) * y * rows, n)
            self.assertLessEqual(x, 2**22)
            self.assertLessEqual(y, 65535)
        with self.assertRaisesRegex(ValueError, "grid"):
            _grid(2**40, 1)

    def test_validate_before_loading_triton(self):
        cfg = Config(1, 2)
        x = torch.ones(3, 5, dtype=torch.float16)
        for invalid in (None, x[0, 0], x[:0], x[:, :0]):
            with self.assertRaisesRegex(ValueError, "nonempty"):
                softmax(invalid, cfg)
        with self.assertRaisesRegex(ValueError, "width"):
            softmax(x.new_empty(16385), cfg)
        with self.assertRaisesRegex(ValueError, "tile"):
            softmax(x.new_empty(8193), Config(2, 4))
        with self.assertRaisesRegex(TypeError, "Config"):
            softmax(x, None)
        with self.assertRaisesRegex(TypeError, "FP16"):
            softmax(x.float(), cfg)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            softmax(x.T, cfg)
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            softmax(x.clone().requires_grad_(), cfg)
        with self.assertRaisesRegex(ValueError, "GPU"):
            TritonSoftmax(cfg)(x)
        with self.assertRaisesRegex(ValueError, "dtype"):
            offline_compile(None, "fp32", 5, cfg)
        with self.assertRaisesRegex(ValueError, "tile"):
            offline_compile(None, "fp16", 16384, Config(2, 4))


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class GPUSoftmaxTests(unittest.TestCase):
    @torch.inference_mode()
    def check_dtype(self, dtype):
        from amd_optimizer.bench import check, device_info

        backend = "rocm" if torch.version.hip else "cuda"
        wave = device_info(backend)["wave_size"]
        rng = torch.Generator(device="cuda").manual_seed(36)
        for shape in ((1,), (13,), (2, 3, 127), (5, 1536), (7, 4093), (3, 16384)):
            width = shape[-1]
            x = torch.randn(shape, device="cuda", generator=rng, dtype=dtype)
            if x.ndim > 1:
                rows = x.reshape(-1, width)
                rows[0].fill_(-2000)
                rows[1, 0] = 2000
                rows[2, ::2] = -torch.inf
            cfg = candidates(width, backend, wave)[0]
            if width == 127:
                cfg = Config(4, 2)  # Split a batch across two groups with a partial tail.
            with self.subTest(shape=shape, config=cfg):
                expected = torch.softmax(x, dim=-1)
                result = TritonSoftmax(cfg).eval()(x)
                verdict = check(result, expected)
                self.assertTrue(verdict["valid"], verdict)
                self.assertTrue((result >= 0).all().item())
                sums = result.float().sum(dim=-1)
                tol = 0.001 if dtype == torch.float16 else 0.005
                torch.testing.assert_close(sums, torch.ones_like(sums), rtol=0, atol=tol)
                if x.ndim > 1:
                    self.assertTrue((result.reshape(-1, width)[2, ::2] == 0).all().item())

    def test_fp16(self):
        self.check_dtype(torch.float16)

    def test_bf16(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")
        self.check_dtype(torch.bfloat16)
