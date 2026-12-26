import importlib.util
import unittest

import torch

from amd_optimizer.qwen_kv8 import make_kv, make_rope_kv


class KVTests(unittest.TestCase):
    def test_invalid_capacity(self):
        for capacity in (0, 1, False, 4.0, -10, 2**31):
            with self.assertRaisesRegex(ValueError, "capacity"):
                make_kv(capacity=capacity)

    def test_reject_before_jit(self):
        op = make_kv()
        x = torch.zeros((1, 4, 1, 128), dtype=torch.bfloat16)
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            op(x, x, x, x)
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, "GPU"):
            op(x, x, x, x)
        self.assertEqual(op.calls, 0)

    def test_rope_reject_before_jit(self):
        op = make_rope_kv()
        args = [torch.empty(1)] * 7
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "inference"):
            op(*args)
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, "GPU"):
            op(*args)
        self.assertEqual(op.calls, 0)


@unittest.skipUnless(
    importlib.util.find_spec("triton") and torch.cuda.is_available(), "requires Triton GPU"
)
class KVGPUTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 unavailable")
        self.rng = torch.Generator(device="cuda").manual_seed(418)

    def tensor(self, n=1, *, transposed=False, shift=0):
        # Exercise every class of BF16 bit pattern including NaNs and signed zeros.
        bits = torch.randint(
            -32768, 32768, (512 * n + shift,), dtype=torch.int16,
            generator=self.rng, device="cuda",
        )
        x = bits[shift:].view(torch.bfloat16)
        if transposed:
            return x.view(1, n, 4, 128).transpose(1, 2)
        return x.view(1, 4, n, 128)

    def assert_bits(self, pair, reference):
        for actual, expected in zip(pair, reference, strict=True):
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

    def update(self, op, prefix, shift=0):
        token = self.tensor(shift=shift), self.tensor()
        reference = tuple(torch.cat((x, y), 2) for x, y in zip(prefix, token, strict=True))
        updated = op(*prefix, *token)
        self.assert_bits(updated, reference)
        self.assert_bits(prefix, tuple(x[:, :, :-1] for x in reference))
        return updated

    @torch.inference_mode()
    def test_dynamic_lengths_layouts_and_tail(self):
        op = make_kv()
        for n in (1, 7, 8, 9, 128, 511, 1025):
            with self.subTest(n=n):
                prefix = self.tensor(n, transposed=True), self.tensor(n, shift=1)
                for shift in (1, 0):
                    updated = self.update(op, prefix, shift)
                    for x, y in zip(prefix, updated, strict=True):
                        self.assertTrue(y.is_contiguous())
                        self.assertNotEqual(x.data_ptr(), y.data_ptr())
                    prefix = updated
        self.assertEqual((op.calls, op.appends), (14, 0))

    @torch.inference_mode()
    def test_lazy_allocation_append_and_overflow(self):
        op = make_kv(capacity=13)
        prefix = self.tensor(7), self.tensor(7, transposed=True)
        first = self.update(op, prefix)
        snapshot = tuple(x.clone() for x in first)
        prefix = first
        for n in range(9, 14):
            prefix = self.update(op, prefix, shift=n % 2)
            for x, y in zip(first, prefix, strict=True):
                self.assertEqual(x.data_ptr(), y.data_ptr())
                self.assertEqual(y.stride(1), 13 * 128)
                self.assertEqual(y.shape[2], n)
        self.assert_bits(first, snapshot)
        with self.assertRaisesRegex(ValueError, "capacity exceeded"):
            op(*prefix, self.tensor(), self.tensor())
        self.assertEqual((op.calls, op.appends), (6, 5))

    @torch.inference_mode()
    def test_branch_reset_and_alias(self):
        op = make_kv(capacity=16)
        first = self.update(op, (self.tensor(2), self.tensor(2)))
        second = self.update(op, first)
        snapshot = tuple(x.clone() for x in second)
        branch = self.update(op, first)
        self.assertNotEqual(branch[0].data_ptr(), second[0].data_ptr())
        self.assert_bits(second, snapshot)
        op.reset()
        fresh = self.update(op, branch)
        self.assertNotEqual(fresh[0].data_ptr(), branch[0].data_ptr())
        # A contiguous one-token view of the first four cached key rows.
        token = fresh[0][:, :1, :4].reshape(1, 4, 1, 128)
        aliased = op(*fresh, token, token)
        self.assertNotEqual(aliased[0].data_ptr(), fresh[0].data_ptr())
        self.assert_bits(aliased, tuple(torch.cat((x, token), 2) for x in fresh))
        self.assertEqual((op.calls, op.appends), (5, 1))

    @torch.inference_mode()
    def test_reject_bad_layout_and_shape(self):
        op = make_kv()
        prefix, token = self.tensor(5), self.tensor()
        for bad in (
            self.tensor(4), prefix.float(), prefix.cpu(), prefix[..., :64], prefix[:, :2],
            prefix[:0], prefix[0], None, self.tensor(10).view(1, 4, 5, 256)[..., ::2],
        ):
            with self.assertRaises(ValueError):
                op(prefix, bad, token, token)
        for bad in (token.float(), token.cpu(), prefix, token[0], prefix[:, :, :1], None):
            with self.assertRaises(ValueError):
                op(prefix, prefix, bad, token)
        self.assertEqual(op.calls, 0)

    @torch.inference_mode()
    def test_rope_matches_separate_rotation_and_concat(self):
        from amd_optimizer.qwen_ops import QwenRope

        rotate, op = QwenRope(), make_rope_kv()
        for n in (1, 2, 3, 128, 513):
            with self.subTest(n=n):
                prefix = self.tensor(n), self.tensor(n, transposed=True)
                for shift in (0, 0, 1):
                    # The projections are three views of the joint GEMV output.
                    packed = torch.randn(
                        4608 + shift, device="cuda", dtype=torch.bfloat16, generator=self.rng,
                    )[shift:]
                    q, k, v = (x.view(1, -1, 1, 128) for x in packed.split((3584, 512, 512)))
                    angle = torch.randn(1, 1, 128, device="cuda", generator=self.rng)
                    cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
                    rq, rk = rotate._decode_7b(q, k, cos, sin)
                    expected = rq, torch.cat((prefix[0], rk), 2), torch.cat((prefix[1], v), 2)
                    run = op if shift else op._decode
                    actual = run(q, k, v, cos, sin, *prefix)
                    self.assert_bits(actual, expected)
                    self.assertTrue(all(x.is_contiguous() for x in actual))
                    for old, updated in zip(prefix, actual[1:], strict=True):
                        self.assertNotEqual(old.data_ptr(), updated.data_ptr())
                    prefix = actual[1:]
        self.assertEqual(op.calls, 15)

    @torch.inference_mode()
    def test_rope_reject_invalid_inputs(self):
        op = make_rope_kv()
        q = self.tensor(7).reshape(1, 28, 1, 128)
        key = self.tensor()
        trig = key[:, 0]
        p = self.tensor(3)
        args = [q, key, key, trig, trig, p, p]
        for index, bad in (
            (0, key), (1, key.float()), (2, p), (3, trig.cpu()), (4, trig[..., :-1]),
            (5, p[..., :64]), (6, self.tensor(6)[:, :, ::2]), (5, None),
        ):
            inputs = args.copy()
            inputs[index] = bad
            with self.assertRaises(ValueError):
                op(*inputs)
        self.assertEqual(op.calls, 0)
