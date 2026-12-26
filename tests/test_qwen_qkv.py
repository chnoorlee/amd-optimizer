import importlib.util
import unittest

import torch
from torch.nn import functional as F

from amd_optimizer.qwen_qkv import _SHAPES, make_qkv


class QKVTests(unittest.TestCase):
    def test_reject_missing_bias(self):
        with self.assertRaisesRegex(ValueError, "biases"):
            make_qkv(*([torch.zeros(1)] * 5), None)

    def test_reject_cpu_before_jit(self):
        with self.assertRaisesRegex(ValueError, "GPU"):
            make_qkv(*([torch.zeros(1)] * 6))


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class QKVGPUTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")

    @torch.inference_mode()
    def test_unpacked_weights_bias_and_output_views(self):
        rng = torch.Generator(device="cuda").manual_seed(357)
        # Small integers produce exact sums across native reduction schedules.
        args = [
            torch.randint(-2, 3, shape, device="cuda", generator=rng).bfloat16()
            for shape in _SHAPES
        ]
        for weight in args[:3]:
            weight[0].zero_()
            weight[0, 0], weight[0, 1] = 1, 1 / 256
        for bias in args[3:]:
            bias[0] = 1 / 256
        op = make_qkv(*args)
        for shift in (0, 0, 1):
            x = torch.ones((1, 3584 + shift), device="cuda", dtype=torch.bfloat16)
            x = x[:, shift:]
            outputs = op(x)
            for y, w, b in zip(outputs, args[:3], args[3:], strict=True):
                self.assertEqual(y.shape, (1, w.shape[0]))
                self.assertTrue(y.is_contiguous())
                self.assertEqual(y[0, 0].item(), 1 + 1 / 128)
                expected = F.linear(x.float(), w.float(), b.float()).bfloat16()
                self.assertTrue(torch.equal(y.view(torch.int16), expected.view(torch.int16)))
        self.assertEqual(op.calls, 3)

    def test_invalid_inputs_and_changed_weight(self):
        args = [torch.empty(shape, device="cuda", dtype=torch.bfloat16) for shape in _SHAPES]
        op = make_qkv(*args)
        x = args[0][:1]
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            op(x)
        with torch.inference_mode():
            for bad in (x.float(), x[0], x.cpu(), x.expand(2, -1), x[:, ::2]):
                with self.assertRaises(ValueError):
                    op(bad)
            with self.assertRaises(ValueError):
                make_qkv(*args[:5], args[-1].float())
            args[0].transpose_(0, 1)
            with self.assertRaisesRegex(ValueError, "unchanged"):
                op._validate()
        self.assertEqual(op.calls, 0)
