import importlib.util
import unittest

import torch

from amd_optimizer.qwen_gemv import make_gemv

from amd_optimizer.qwen_residual import _config, make_projection


class ResidualProjectionTests(unittest.TestCase):
    def test_offline_variants(self):
        from amd_optimizer.compile_eager import jobs

        def additions(dtype):
            def collect(flag):
                return {
                    (name, tuple(shape), label)
                    for name, shape, label, _ in jobs(None, dtype, include_residual=flag)
                }
            return collect(True) - collect(False)

        self.assertEqual(additions("fp16"), set())
        self.assertEqual(additions("bf16"), {
            ("project", (3584, 18944), "residual"),
            ("project", (3584, 3584), "residual"),
            ("stream", (18944, 3584), "packed"),
            ("gateup", (18944, 3584), "tuned"),
        })

    def test_supported_tiles(self):
        for k, lanes in ((3584, 16), (18944, 32)):
            constants, _ = _config(k)
            self.assertEqual(constants["K"], k)
            self.assertEqual(constants["S"], lanes)
            self.assertEqual(3584 % constants["BM"], 0)
            self.assertEqual(k % (lanes * 8), 0)

    def test_invalid_weight_and_width(self):
        for k in (3584.0, 512, 0, None):
            with self.assertRaises(ValueError):
                _config(k)
        for w in (None, torch.empty((1, 1), dtype=torch.bfloat16)):
            with self.assertRaisesRegex(ValueError, "GPU"):
                make_projection(w)


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class ResidualProjectionGPUTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")

    @torch.inference_mode()
    def test_reduction_rounding_offsets_and_cached_launch(self):
        for k, s in ((3584, 16), (18944, 32)):
            with self.subTest(k=k):
                w = torch.zeros((3584, k), device="cuda", dtype=torch.bfloat16)
                # The unit in row 0 is lost in its own lane. Row 2 depends on the tree.
                w[0, 0], w[0, s], w[0, 2 * s] = 2**30, 1, -(2**30)
                w[1, 0], w[1, 1], w[1, s] = 2**30, 1, -(2**30)
                w[2, 0], w[2, 1], w[2, s // 2] = 2**30, 1, -(2**30)
                # Two ties at projection rounding, then another at residual rounding.
                w[3:6, 0] = 1
                w[3, 1], w[4, 1], w[-1, -1] = 2**-8, 3 * 2**-8, -7
                r = torch.zeros((1, 1, 3584), device="cuda", dtype=torch.bfloat16)
                r[..., 3:5], r[..., 5], r[..., -1] = -1, 2**-8, 3
                expected = torch.zeros_like(r)
                expected[..., 1:3], expected[..., 4], expected[..., 5] = 1, 2**-6, 1
                expected[..., -1] = -4
                op = make_projection(w)
                for dx, dr in ((0, 0), (0, 0), (1, 0), (0, 1), (0, 0)):
                    x = w.new_ones((1, k + dx))[:, dx:]
                    residual = w.new_empty((1, 1, 3584 + dr))[:, :, dr:]
                    residual.copy_(r)
                    actual = op._decode(x, residual)
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertTrue(
                        torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                    )
                    self.assertTrue(torch.equal(residual.view(torch.int16), r.view(torch.int16)))
                self.assertEqual(op.calls, 5)

    @torch.inference_mode()
    def test_matches_existing_gemv_plus_residual_bitwise(self):
        rng = torch.Generator(device="cuda").manual_seed(352)

        def rand(*shape):
            return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=rng)

        for k in (3584, 18944):
            with self.subTest(k=k):
                w = rand(3584, k) / 64
                ref, project = make_gemv(w), make_projection(w)
                for _ in range(8):
                    x, r = rand(1, k), rand(1, 1, 3584)
                    expected = r + torch.nn.functional.linear(x, w)
                    self.assertTrue(torch.equal(expected.view(torch.int16), (r + ref(x)).view(torch.int16)))
                    actual = project(x, r)
                    self.assertTrue(
                        torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                    )

    def test_guard_input_residual_and_bound_storage(self):
        w = torch.zeros((3584, 3584), dtype=torch.bfloat16, device="cuda")
        op = make_projection(w)
        x, r = w[:1], w[:1].unsqueeze(0)
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            op(x, r)
        with torch.inference_mode():
            for bad in (x[0], x.cpu(), x.float(), w[:2], x[:, :10], w.T[:1]):
                with self.assertRaises(ValueError):
                    op._decode(bad, r)
            for bad in (r[0], r.cpu(), r.float(), r[..., :7], w.T[:1].unsqueeze(0)):
                with self.assertRaises(ValueError):
                    op._decode(x, bad)
            w.set_(torch.empty_like(w))
            with self.assertRaisesRegex(ValueError, "unchanged"):
                op._validate()
            with self.assertRaisesRegex(ValueError, "unchanged"):
                op(x, r)
        self.assertEqual(op.calls, 0)
