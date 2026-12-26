import importlib.util
import math
import unittest

import torch

from amd_optimizer import attention as attn


class AttentionTests(unittest.TestCase):
    def test_candidate_shapes_and_features(self):
        for backend, wave in (("cuda", 32), ("rocm", 32), ("rocm", 64)):
            for dim in (16, 32, 64, 128):
                for q_len in (1, 2, 99):
                    space = attn.candidates(q_len, 107, dim, backend, wave)
                    self.assertGreaterEqual(len(space), 5)
                    self.assertEqual(len(space), len({cfg.key() for cfg in space}))
                    self.assertEqual(len(space), len({cfg.features() for cfg in space}))
                    for cfg in space:
                        self.assertEqual(cfg.block_q == 1, q_len == 1)
                        self.assertTrue(all(math.isfinite(x) for x in cfg.features()))
        self.assertNotEqual(
            attn.candidates(1, 128, 64, "rocm", 32), attn.candidates(1, 128, 64, "rocm", 64)
        )

    def test_invalid_candidates(self):
        for args in (
            (0, 1, 16, "cuda", 32),
            (7, 6, 16, "rocm", 64),
            (1, 2, 12, "rocm", 32),
            (1, 2, 64, "cuda", 64),
            (1, 2, 64, "cpu", 32),
            (1, 2, 64, "rocm", 16),
        ):
            with self.assertRaises(ValueError):
                attn.candidates(*args)
        for args in ((0, 64, 4), (16, 8, 4), (32, 32, 3), (True, 32, 1)):
            with self.assertRaises(ValueError):
                attn.Config(*args)

    def test_lower_right_cache_offset_and_head_grouping(self):
        # Two queries appended to a two-token prefix. Uniform logits give prefix means.
        q = torch.zeros(1, 4, 2, 16, dtype=torch.float16)
        k = torch.zeros(1, 2, 4, 16, dtype=q.dtype)
        v = torch.tensor([[1, 2, 3, 10], [2, 4, 6, 20]], dtype=q.dtype)
        v = v[None, :, :, None].expand_as(k)
        out = attn.reference(q, k, v)
        expected = torch.tensor([[[2, 4], [2, 4], [4, 8], [4, 8]]], dtype=q.dtype)
        torch.testing.assert_close(out, expected[..., None].expand_as(q))
        last = attn.reference(q[:, :, -1:], k, v)
        torch.testing.assert_close(last, out[:, :, -1:])

    def test_rope_uses_halves_and_accepts_a_shared_table(self):
        q = torch.arange(2 * 3 * 2 * 16, dtype=torch.bfloat16).view(2, 3, 2, 16)
        k = q[:, :1]
        cos = torch.zeros(1, 2, 16, dtype=torch.float32)
        cos[:, 0] = 1
        for actual, x in zip(attn.rope_reference(q, k, cos, 1 - cos), (q, k)):
            self.assertEqual(actual.dtype, x.dtype)
            torch.testing.assert_close(actual[:, :, 0], x[:, :, 0])
            torch.testing.assert_close(actual[:, :, 1, :8], -x[:, :, 1, 8:])
            torch.testing.assert_close(actual[:, :, 1, 8:], x[:, :, 1, :8])

    def test_input_contract_checked_before_launch(self):
        q = torch.zeros(1, 4, 3, 16, dtype=torch.float16)
        k = q[:, :2]
        cfg = attn.Config(16, 16, 2)
        table = q[:, 0]
        with self.assertRaisesRegex(ValueError, "GPU"):
            attn.causal(q, k, k, cfg)
        with self.assertRaisesRegex(ValueError, "GPU"):
            attn.rope(q, k, table, table)
        with self.assertRaisesRegex(ValueError, "divisible"):
            attn.causal(q[:, :3], k, k, cfg)
        with self.assertRaisesRegex(ValueError, "K/V"):
            attn.causal(q, k, k[:, :, :1], cfg)
        with self.assertRaisesRegex(ValueError, "q_len"):
            attn.causal(q, k[:, :, :1], k[:, :, :1], cfg)
        with self.assertRaisesRegex(TypeError, "dtype"):
            attn.causal(q, k, k.float(), cfg)
        with self.assertRaisesRegex(ValueError, "cache"):
            attn.rope(q[:, :, :1], k, table, table)
        with self.assertRaisesRegex(ValueError, "cos"):
            attn.rope(q, k, table[0], table)
        with self.assertRaisesRegex(TypeError, "cos"):
            attn.rope(q, k, table.float(), table)
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            attn.causal(q.clone().requires_grad_(), k, k, cfg)


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class GPUAttentionTests(unittest.TestCase):
    @torch.inference_mode()
    def check_attention(self, dtype):
        rng = torch.Generator(device="cuda").manual_seed(73)

        def randn(*shape):
            return torch.randn(shape, generator=rng, device="cuda", dtype=dtype)

        def compare(actual, expected):
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertTrue(actual.is_contiguous())
            self.assertTrue(torch.isfinite(actual).all().item())
            diff = actual.float() - expected.float()
            lim = 0.002 if dtype == torch.float16 else 0.016
            self.assertLessEqual(diff.norm().item(), lim * expected.float().norm().item())
            self.assertLessEqual(diff.abs().max().item(), lim * 2 * expected.abs().max().item())

        # Non-contiguous, cropped KV cache, tail masks, grouped heads and multiple batches.
        for nq, nk, dim, cfg in (
            (1, 85, 64, attn.Config(1, 32, 2)),
            (19, 41, 64, attn.Config(16, 16, 2)),
            (65, 65, 128, attn.Config(32, 32, 4)),
        ):
            with self.subTest(dtype=dtype, nq=nq, nk=nk, dim=dim):
                q = randn(2, nq, 6, dim).transpose(1, 2)
                k = randn(2, 2, nk + 7, dim)[:, :, 3 : 3 + nk]
                v = randn(2, nk, 2, dim * 2).transpose(1, 2)[..., ::2]
                compare(attn.causal(q, k, v, cfg), attn.reference(q, k, v))
                # A late, much larger score forces the online softmax to rescale.
                q.zero_()
                q[..., 0] = 1
                k.zero_()
                k[:, :, -1, 0] = 2048
                out = attn.causal(q, k, v, cfg)
                compare(out, attn.reference(q, k, v))
                torch.testing.assert_close(out[:, :, -1], v[:, :, -1].repeat_interleave(3, 1))

        q = randn(2, 11, 14, 64).transpose(1, 2)
        k = randn(2, 2, 11, 128)[..., ::2]
        for trig in (randn(1, 11, 128), randn(2, 11, 128).float()):
            inputs = q, k, trig[..., ::2], trig[..., 1::2]
            for actual, expected in zip(attn.rope(*inputs), attn.rope_reference(*inputs)):
                compare(actual, expected)

    def test_fp16(self):
        self.check_attention(torch.float16)

    def test_bf16(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")
        self.check_attention(torch.bfloat16)
