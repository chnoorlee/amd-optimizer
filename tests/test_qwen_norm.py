import importlib.util
import unittest

import torch

from amd_optimizer.qwen_norm import make_norm, offline_compile


def norm_with(weight, eps=1e-6):
    norm = torch.nn.Module().eval()
    norm.weight = torch.nn.Parameter(weight, requires_grad=False)
    norm.variance_epsilon = eps
    return norm


class NormValidationTests(unittest.TestCase):
    def test_reject_invalid_norm_before_jit(self):
        for weight in (torch.ones(4), torch.ones((2, 2), dtype=torch.bfloat16)):
            with self.assertRaisesRegex(ValueError, "one-dimensional"):
                make_norm(norm_with(weight))
        weight = torch.ones(128, dtype=torch.float16)
        for eps in (0, -1, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "epsilon"):
                make_norm(norm_with(weight, eps))
        with self.assertRaisesRegex(ValueError, "GPU"):
            make_norm(norm_with(weight))

    def test_offline_inputs(self):
        with self.assertRaisesRegex(ValueError, "width"):
            offline_compile(None, "fp16", 0)
        for dtype, native in (("float", True), ("bf16", 1)):
            with self.assertRaisesRegex(ValueError, "fp16"):
                offline_compile(None, dtype, 128, native)


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class NormGPUTests(unittest.TestCase):
    @torch.inference_mode()
    def check_dtype(self, dtype):
        rng = torch.Generator(device="cuda").manual_seed(79)
        for width in (1536, 2048, 3584):
            w = torch.randn(width, device="cuda", dtype=dtype, generator=rng)
            norm = norm_with(w)
            for native in (False, True):
                run = make_norm(norm, native_mean=native)
                for length, shift in ((1, 0), (13, 0), (1, 0), (1, 1)):
                    with self.subTest(width=width, length=length, shift=shift, native=native):
                        x = torch.randn(
                            length * width + shift, device="cuda", dtype=dtype, generator=rng
                        )[shift:].view(1, length, width)
                        if length > 1:
                            x[:, 0].zero_()
                        f = x.float()
                        unit = f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-6)
                        expected = unit.to(dtype) * w
                        result = run(hidden_states=x)
                        if native:
                            if length == 1:
                                run._validate()
                                before = run.calls
                                saved = x.clone()
                                decoded = run._decode(x)
                                self.assertEqual(run.calls, before + 1)
                                self.assertTrue(torch.equal(x, saved))
                                self.assertTrue(
                                    torch.equal(decoded.view(torch.int16), result.view(torch.int16))
                                )
                            self.assertTrue(torch.equal(run(x, squares=f.square()), result))
                            with self.assertRaises(ValueError):
                                run(x, squares=x)
                        else:
                            with self.assertRaises(ValueError):
                                run(x, squares=f.square())
                        # Rounding before the weight is observable for many elements.
                        self.assertFalse(torch.equal(expected, (unit * w).to(dtype)))
                        self.assertGreater((result == expected).float().mean().item(), 0.99)
                        torch.testing.assert_close(
                            result, expected, rtol=2 * torch.finfo(dtype).eps, atol=1e-5
                        )

    def test_fp16(self):
        self.check_dtype(torch.float16)

    def test_bf16(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")
        self.check_dtype(torch.bfloat16)

    def test_bound_state_and_inputs(self):
        norm = norm_with(torch.ones(128, device="cuda", dtype=torch.float16))
        run = make_norm(norm)
        x = norm.weight.view(1, 1, -1)
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            run(x)
        with torch.inference_mode():
            for bad in (x.expand(2, 1, -1), x[..., ::2], x.float()):
                with self.assertRaisesRegex(ValueError, "contiguous"):
                    run(bad)
            norm.variance_epsilon = 1e-5
            with self.assertRaisesRegex(ValueError, "changed"):
                run(x)
            with self.assertRaisesRegex(ValueError, "changed"):
                run._validate()
            norm.variance_epsilon = 1e-6
            norm.weight.set_(torch.ones(129, device="cuda", dtype=torch.float16)[1:])
            with self.assertRaisesRegex(ValueError, "changed"):
                run._validate()
