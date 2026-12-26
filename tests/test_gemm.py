import importlib.util
import math
import unittest
from dataclasses import asdict

import torch
from torch.nn import functional as F

from amd_optimizer import gemm


class ProjectionTests(unittest.TestCase):
    def test_space_for_short_and_long_inputs(self):
        for backend, wave in (("rocm", 64), ("rocm", 32), ("cuda", 32)):
            for m in (1, 2, 4, 5, 128, 2048):
                for n, k, gated in ((1, 1, False), (22016, 4096, True), (4096, 11008, False)):
                    with self.subTest(backend=backend, wave=wave, m=m, n=n, k=k):
                        space = gemm.candidates(m, n, k, backend, wave, gated)
                        self.assertTrue(space)
                        self.assertEqual(len(space), len({cfg.key() for cfg in space}))
                        self.assertEqual(len(space), len({cfg.features() for cfg in space}))
                        self.assertEqual(any(c.block_m == 1 for c in space), m <= 4)
                        self.assertEqual(any(c.block_m > 1 for c in space), m > 1)
                        for cfg in space:
                            self.assertEqual(cfg, gemm.Config(**asdict(cfg)))
                            self.assertTrue(all(math.isfinite(v) for v in cfg.features()))
                            self.assertLessEqual(cfg.num_warps * wave, 256)
                            if cfg.block_m > 1:
                                buffers = cfg.block_m + cfg.block_n * (2 if gated else 1)
                                self.assertLessEqual(
                                    2 * buffers * cfg.block_k * cfg.num_stages, 49152
                                )

    def test_wave_size_and_pipeline_depth(self):
        def space(backend, wave):
            return gemm.candidates(128, 22016, 4096, backend, wave, True)

        self.assertNotEqual(space("rocm", 32), space("rocm", 64))
        self.assertNotEqual(space("rocm", 32), space("cuda", 32))

    def test_bad_dimensions_and_options(self):
        for args in (
            (0, 8, 3, "rocm", 64),
            (2**31, 1, 1, "rocm", 64),
            (1, 0, 3, "rocm", 64),
            (1, 8, -1, "rocm", 64),
            (1, 7, 3, "rocm", 32, True),
            (1, 8, 3, "cpu", 32),
            (1, 8, 3, "cuda", 64),
            (1, 8, 3, "rocm", 16),
        ):
            with self.assertRaises(ValueError):
                gemm.candidates(*args)
        for args in ((1, 8, 1024, 2, 1), (8, 32, 64, 4, 1), (16, 16, 8, 1, 1)):
            with self.assertRaises(ValueError):
                gemm.Config(*args)

    def test_reject_before_dispatch(self):
        cfg = gemm.candidates(2, 8, 3, "rocm", 64)[0]
        x = torch.ones(2, 3, dtype=torch.float16)
        w = torch.ones(8, 3, dtype=x.dtype)
        with self.assertRaisesRegex(ValueError, "even"):
            gemm.linear(x, w[:7], cfg, gated=True)
        with self.assertRaisesRegex(ValueError, "input"):
            gemm.linear(x, w.T, cfg)
        with self.assertRaisesRegex(TypeError, "FP16"):
            gemm.linear(x, w.float(), cfg)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            gemm.linear(x, w[::2], cfg)
        with self.assertRaisesRegex(TypeError, "Config"):
            gemm.linear(x, w, None)
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            gemm.linear(x, w.detach().requires_grad_(True), cfg)
        with self.assertRaisesRegex(ValueError, "GPU"):
            gemm.linear(x, w, cfg)
        with self.assertRaisesRegex(ValueError, "dtype"):
            gemm.offline_compile(None, "fp32", 2, 8, 3, cfg)
        with self.assertRaisesRegex(ValueError, "grid"):
            gemm.offline_compile(None, "fp16", 2**20, 2**20, 1, cfg)


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class GPUProjectionTests(unittest.TestCase):
    @torch.inference_mode()
    def check_dtype(self, dtype):
        from amd_optimizer.bench import check, device_info

        backend = "rocm" if torch.version.hip else "cuda"
        wave = device_info(backend)["wave_size"]
        rand = torch.Generator(device="cuda").manual_seed(42)

        def draw(*shape):
            return torch.randn(shape, device="cuda", generator=rand, dtype=dtype)

        # K tails, partial output tiles, multiple row groups, arbitrary batch dims.
        for shape, n, gated in (
            ((529,), 51, False),
            ((2, 513), 130, True),
            ((2, 73, 67), 99, False),
            ((3, 7, 97), 202, True),
            ((0, 7), 22, True),
        ):
            m, k = math.prod(shape[:-1]), shape[-1]
            cfg = gemm.candidates(max(1, m), n, k, backend, wave, gated)[0]
            x, w = draw(*shape), draw(n, k) / math.sqrt(k)
            expected = F.linear(x, w)
            if gated:
                gate, up = expected.chunk(2, dim=-1)
                expected = F.silu(gate) * up
            with self.subTest(shape=shape, gated=gated, cfg=cfg):
                result = gemm.linear(x, w, cfg, gated=gated)
                self.assertEqual(result.shape, expected.shape)
                self.assertEqual(result.dtype, dtype)
                if m:
                    verdict = check((result, x), (expected, x))
                    self.assertTrue(verdict["valid"], verdict)

    def test_fp16(self):
        self.check_dtype(torch.float16)

    def test_bf16(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")
        self.check_dtype(torch.bfloat16)
