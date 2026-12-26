import importlib.util
import unittest

import torch

from amd_optimizer.qwen_square import make_add_square


class AddSquareTests(unittest.TestCase):
    def test_reject_grad_and_cpu_before_jit(self):
        run = make_add_square()
        x = torch.zeros(1, 1, 3584, dtype=torch.bfloat16)
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            run(x, x)
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, "GPU"):
            run(x, x)
        self.assertEqual(run.calls, 0)


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class AddSquareGPUTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")

    @torch.inference_mode()
    def test_round_before_squaring_and_cached_launch(self):
        run = make_add_square()
        rng = torch.Generator(device="cuda").manual_seed(842)
        for length, shift in ((1, 0), (17, 0), (1, 0), (1, 1)):
            with self.subTest(length=length, shift=shift):
                data = torch.randn(
                    2, length * 3584 + shift, device="cuda", dtype=torch.bfloat16, generator=rng
                )
                x, r = data[:, shift:].view(2, 1, length, 3584).unbind()
                x[0, 0, :2] = 1
                r[0, 0, 0], r[0, 0, 1] = 1 / 256, 3 / 256
                expected = x + r
                squares = expected.float().square()
                self.assertFalse(torch.equal(squares, (x.float() + r.float()).square()))
                out, actual = run(x, r)
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertEqual(actual.dtype, torch.float32)
                self.assertTrue(torch.equal(out.view(torch.int16), expected.view(torch.int16)))
                self.assertTrue(torch.equal(actual.view(torch.int32), squares.view(torch.int32)))
        self.assertEqual(run.calls, 4)

    @torch.inference_mode()
    def test_reject_incompatible_inputs(self):
        run = make_add_square()
        x = torch.zeros(1, 2, 3584, dtype=torch.bfloat16, device="cuda")
        for bad in (
            x[0],
            x.expand(2, 2, 3584),
            x[:, :0],
            x[..., :128].contiguous(),
            x[:, :1].expand_as(x),
            x.half(),
            x.cpu(),
        ):
            for a, b in ((bad, bad), (x, bad)):
                with self.assertRaises(ValueError):
                    run(a, b)
        self.assertEqual(run.calls, 0)
