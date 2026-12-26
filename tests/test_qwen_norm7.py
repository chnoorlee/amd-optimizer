import importlib.util
import unittest
from types import SimpleNamespace

import torch

from amd_optimizer.qwen_norm7 import make_norm7


def _module(weight):
    return SimpleNamespace(weight=weight, variance_epsilon=1e-6, training=False)


class Norm7ValidationTests(unittest.TestCase):
    def test_invalid_weight(self):
        for w in (
            torch.ones(4, dtype=torch.bfloat16),
            torch.ones(3584, dtype=torch.float16),
            torch.ones(3584, dtype=torch.bfloat16),
        ):
            with self.assertRaises(ValueError):
                make_norm7(_module(w))


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class Norm7GPUTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")

    @torch.inference_mode()
    def test_decode_and_prefill(self):
        rng = torch.Generator(device="cuda").manual_seed(1201)
        w = torch.randn(3584, dtype=torch.bfloat16, device="cuda", generator=rng)
        op = make_norm7(_module(w))
        decode_count = 0
        for i, (n, offset) in enumerate(((1, 0), (1, 0), (1, 1), (13, 0), (1, 0))):
            x = torch.randn(n * 3584 + offset, dtype=w.dtype, device=w.device, generator=rng)
            x = x[offset:].view(1, n, 3584)
            if i == 4:
                x.zero_()
                x[..., 0] = -0.0
            saved = x.clone()
            mean = x.float().square().mean(-1, keepdim=True)
            normalized = x.float() * torch.rsqrt(mean + 1e-6)
            expected = normalized.bfloat16() * w
            actual = op._decode(x) if i in (1, 2) else op(hidden_states=x)
            decode_count += int(n == 1)
            self.assertEqual((op.calls, op.norm7_calls), (i + 1, decode_count))
            self.assertTrue(torch.equal(x.view(torch.int16), saved.view(torch.int16)))
            self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

    def test_guards(self):
        w = torch.ones(3584, dtype=torch.bfloat16, device="cuda")
        mod = _module(w)
        op = make_norm7(mod)
        x = w.view(1, 1, -1)
        with torch.enable_grad(), self.assertRaises(RuntimeError):
            op(x)
        with torch.inference_mode():
            for invalid in (x.float(), x[0], x.expand(1, 2, -1), x[..., ::2], x.cpu()):
                with self.assertRaises(ValueError):
                    op._decode(invalid)
            mod.variance_epsilon = 1e-4
            with self.assertRaisesRegex(ValueError, "changed"):
                op(x)
            mod.variance_epsilon = 1e-6
            mod.weight = w.clone()
            with self.assertRaisesRegex(ValueError, "changed"):
                op._validate()
        self.assertEqual((op.calls, op.norm7_calls), (0, 0))
