import importlib.util
import unittest

import torch
from torch.nn import functional as F

from amd_optimizer.qwen_gqa8 import make_gqa


SCALE = 128**-0.5


class GQA8Tests(unittest.TestCase):
    def test_invalid_config_before_jit(self):
        for options in (dict(block=16), dict(block=32.0), dict(warps=True),
                        dict(warps=3), dict(split=1)):
            with self.assertRaises(ValueError):
                make_gqa(**options)

    def test_reject_training_and_cpu_before_jit(self):
        op = make_gqa()
        x = torch.empty(1)
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            op(x, x, x, SCALE)
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, "GPU"):
            op(x, x, x, SCALE)
        self.assertEqual(op.calls, 0)


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class GQA8GPUTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")
        self.rng = torch.Generator(device="cuda").manual_seed(683)

    def random(self, *shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=self.rng)

    @torch.inference_mode()
    def test_lengths_layouts_and_group_mapping(self):
        op = make_gqa()
        q = self.random(1, 28, 1, 256)[..., ::2]
        # Poison every slot after the valid prefix to catch out-of-range reads.
        k = torch.full((1, 4, 4100, 128), torch.nan, device="cuda", dtype=q.dtype)
        v = torch.full((1, 4100, 4, 128), torch.nan, device="cuda", dtype=q.dtype)
        v = v.transpose(1, 2)
        values = torch.arange(1, 5, device="cuda", dtype=q.dtype).reshape(1, 4, 1, 1)
        expected = values.repeat_interleave(7, dim=1).expand_as(q).contiguous()
        lengths = (1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2034, 4096)
        for n in lengths:
            k[:, :, :n].zero_()
            v[:, :, :n].copy_(values)
            result = op(q, k[:, :, :n], v[:, :, :n], SCALE)
            self.assertTrue(result.is_contiguous())
            self.assertTrue(torch.equal(result.view(torch.int16), expected.view(torch.int16)))
        self.assertEqual(op.calls, len(lengths))

    @torch.inference_mode()
    def test_nonuniform_attention_on_strided_kv(self):
        op = make_gqa()
        q = self.random(1, 28, 1, 128)
        for n in (1, 37, 97, 257, 4096):
            k = self.random(1, n, 4, 128).transpose(1, 2)
            v = self.random(1, 4, n, 256)[..., 1::2]
            result = op(q, k, v, SCALE)
            reference = F.scaled_dot_product_attention(
                q, k.contiguous(), v.contiguous(), scale=SCALE, enable_gqa=True
            )
            # Portable smoke test only. The deployment gate compares every bit
            # on the target SDPA backend, including the model's actual caches.
            torch.testing.assert_close(result, reference, atol=0.01, rtol=0.01)
            if n == 1:
                self.assertTrue(torch.equal(result.view(torch.int16), reference.view(torch.int16)))

    @torch.inference_mode()
    def test_fused_prefix_append_matches_separate_passes(self):
        from amd_optimizer.qwen_kv8 import make_rope_kv

        op, rope = make_gqa(), make_rope_kv()
        q = self.random(1, 28, 1, 128)
        k, v = self.random(2, 1, 4, 1, 128)
        cos, sin = self.random(2, 1, 1, 128)
        for length in (2, 32, 33, 128, 129, 256, 257, 2034, 4096):
            for transposed in (True, False):
                old = self.random(2, 1, length - 1, 4, 128).transpose(2, 3)
                if not transposed:
                    old = old.contiguous()
                original = old.clone()
                qr, kr, vr = rope(q, k, v, cos, sin, *old)
                expected = op(qr, kr, vr, SCALE)
                result, keys, values = op._decode(q, *old, SCALE, (k, v, cos, sin))
                for actual, reference in ((keys, kr), (values, vr), (result, expected),
                                          (old, original)):
                    self.assertTrue(torch.equal(actual.view(torch.int16),
                                                reference.view(torch.int16)), length)

    @torch.inference_mode()
    def test_henry_flash_bitwise_and_launcher_reuse(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or not torch.__version__.startswith("2.8.")
                or torch.cuda.get_device_properties(0).multi_processor_count < 64):
            self.skipTest("targets Henry's SM89 flash attention reduction")
        op = make_gqa()
        lengths = (1, 31, 32, 33, 53, 65, 113, 128, 129, 255, 256, 257, 511,
                   512, 513, 2034, 2048, 2049, 4095, 4096)
        for scale in (0.25, 1.0, 2.0, 5.0):
            q = self.random(1, 28, 1, 128) * scale
            k, v = self.random(2, 1, 4, 4100, 128)
            for n in lengths:
                args = q, k[:, :, :n], v[:, :, :n]
                result = op._decode(*args, SCALE)
                reference = F.scaled_dot_product_attention(*args, scale=SCALE, enable_gqa=True)
                self.assertTrue(torch.equal(result.view(torch.int16), reference.view(torch.int16)),
                                f"mismatch at {n} keys with query multiplier {scale}")
        self.assertEqual(op.calls, len(lengths) * 4)

    @torch.inference_mode()
    def test_invalid_shapes_dtype_and_scale(self):
        op = make_gqa()
        q = self.random(1, 28, 1, 128)
        k = self.random(1, 4, 4097, 128)
        v = k[:, :, :7]
        for bad in (q.float(), q[:, :27], q.repeat(1, 1, 2, 1), q.cpu()):
            with self.assertRaises(ValueError):
                op(bad, v, v, SCALE)
        for bad in (k, k[:, :, :0], v[:, :3], v[:, :, :, :127], v[0]):
            with self.assertRaises(ValueError):
                op(q, bad, bad, SCALE)
        with self.assertRaises(ValueError):
            op(q, v, v[:, :, :4], SCALE)
        for bad in (0, -1, float("nan"), float("inf"), None):
            with self.assertRaises(ValueError):
                op(q, v, v, bad)
        self.assertEqual(op.calls, 0)
