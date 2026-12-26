import importlib.util
import unittest

import torch
from torch.nn import functional as F

from amd_optimizer.qwen_swiglu import make_swiglu


class SwiGLUTests(unittest.TestCase):
    def test_reject_grad_and_cpu_before_jit(self):
        op = make_swiglu()
        x = torch.zeros(1, 18944, dtype=torch.bfloat16)
        for run in (op, op._decode_inplace):
            with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
                run(x, x)
            with torch.inference_mode(), self.assertRaises(ValueError):
                run(x, x)
        self.assertEqual(op.calls, 0)


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class SwiGLUGPUTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")

    @torch.inference_mode()
    def test_every_finite_bf16_gate(self):
        op = make_swiglu()
        bits = torch.arange(4 * 18944, device="cuda", dtype=torch.int32).short()
        x = bits.view(torch.bfloat16).view(1, 4, 18944)
        x.masked_fill_(~torch.isfinite(x), 0)
        for up in (torch.ones_like(x), torch.full_like(x, -0.625)):
            expected = F.silu(x) * up
            self.assertTrue(torch.equal(op(x, up).view(torch.int16), expected.view(torch.int16)))
        self.assertEqual(op.calls, 2)

    @torch.inference_mode()
    def test_rounding_cached_launch_stream_and_offsets(self):
        op = make_swiglu()
        streams = (torch.cuda.current_stream(), torch.cuda.Stream())
        for i, shift in enumerate((0, 0, 1, 0)):
            with torch.cuda.stream(streams[i % 2]):
                data = torch.randn(2, 18944 + shift, device="cuda", dtype=torch.bfloat16)
                x, u = data[:, shift:].view(2, 1, 18944).unbind()
                ref = F.silu(x) * u
                once = (F.silu(x.float()) * u.float()).to(x.dtype)
                self.assertFalse(torch.equal(ref, once))
                original = data.clone()
                out = op(x, u)
                self.assertTrue(torch.equal(ref.view(torch.int16), out.view(torch.int16)))
                self.assertTrue(torch.equal(data, original))
                consumed = op._decode_inplace(x, u)
                self.assertIs(consumed, x)
                self.assertTrue(torch.equal(x.view(torch.int16), ref.view(torch.int16)))
                self.assertTrue(torch.equal(data[1], original[1]))
        self.assertEqual(op.calls, 8)

    @torch.inference_mode()
    def test_reject_incompatible_or_aliasing_projections(self):
        op = make_swiglu()
        x = torch.zeros(1, 18944, dtype=torch.bfloat16, device="cuda")
        for bad in (x[0], x[:, :0], x[:, :-1], x.expand(2, -1), x.half(), x.cpu()):
            for run in (op, op._decode_inplace):
                for a, b in ((bad, x), (x, bad)):
                    with self.assertRaises(ValueError):
                        run(a, b)
        y = torch.zeros(1, 18945, dtype=x.dtype, device=x.device)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            op._decode_inplace(y[:, :-1], y[:, 1:])
        self.assertEqual(op.calls, 0)
