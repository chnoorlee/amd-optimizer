"""Check short QKV row reuse, BF16 partition order, and the v15 fallback."""
import importlib.util
import unittest
from unittest.mock import Mock, patch

import torch
from torch.nn.functional import linear

from amd_optimizer import attention15, attention18
from amd_optimizer.attention13 import SIZES


class TestDispatch18(unittest.TestCase):
    def make_op(self):
        op = attention15._Projection.__new__(attention15._Projection)
        op.n = sum(SIZES)
        op.biases = tuple(torch.empty(n, dtype=torch.bfloat16) for n in SIZES)
        op.device = torch.device("cpu")
        op.args = (object(), object(), torch.empty(2, dtype=torch.uint8), object())
        op._validate = Mock()
        op.gemm_calls = 0
        return op

    def test_every_column_unpacked_by_one_program(self):
        op = self.make_op()
        a, b, warps, stages = attention18.TILE
        self.assertTrue(all(width % b == 0 for width in SIZES))
        self.assertEqual(attention18.OPTIONS, dict(num_warps=warps, num_stages=stages,
                                                  enable_fp_fusion=False))
        for m in (52, 64):
            old_grid, old_a, old_b, *_ = attention15.config(m, op.n, False)
            self.assertEqual((m + old_a - 1) // old_a, 2)
            self.assertEqual((m + a - 1) // a, 1)
            self.assertEqual(old_a * old_b, a * b)
            self.assertEqual(old_grid, (op.n // b,))
            x = torch.empty((1, m, 3584), dtype=torch.bfloat16)
            for side_rows in (0, 2):
                op.side_rows = side_rows
                with patch.object(attention15, "kernel") as kernel, \
                        patch.object(attention18, "_check") as check, \
                        patch.object(op, "prefill", side_effect=AssertionError):
                    out = attention18.prefill(x, op)
                check.assert_called_once_with(x, x.shape, op.device)
                kernel.return_value.__getitem__.assert_called_once_with((op.n // b,))
                launch = kernel.return_value.__getitem__.return_value
                launch.assert_called_once()
                args, kwargs = launch.call_args
                self.assertEqual(kwargs, attention18.OPTIONS)
                self.assertEqual(args[3].dtype, torch.uint16)
                self.assertEqual(args[-5:], (m, op.n, a, b, bool(op.side_rows)))
                for src, dst in zip(args[5:11], (*op.biases, *out), strict=True):
                    self.assertIs(src, dst)
                self.assertEqual([y.shape for y in out], [(1, m, n) for n in SIZES])
        self.assertEqual(op.gemm_calls, 4)
        self.assertEqual(op._validate.call_count, 4)

    def test_fallback_for_other_lengths_and_alignment(self):
        op = self.make_op()
        with patch.object(attention15, "kernel", side_effect=AssertionError), \
                patch.object(op, "prefill") as previous:
            for m in (1, 51, 53, 65, 2033):
                x = torch.empty(1, m, 3584, dtype=torch.bfloat16)
                self.assertIs(attention18.prefill(x, op), previous.return_value)
                previous.assert_called_with(x)
            x = torch.empty(1, 52, 3584, dtype=torch.bfloat16)
            odd = x.new_empty(x.numel() + 1)[1:].view_as(x)
            self.assertIs(attention18.prefill(odd, op), previous.return_value)
            previous.assert_called_with(odd)
            op.biases = (*op.biases[:2], x.new_empty(513)[1:])
            self.assertIs(attention18.prefill(x, op), previous.return_value)
            previous.assert_called_with(x)
        self.assertEqual(op.gemm_calls, 0)

    def test_reject_invalid_projection_or_prompt(self):
        op = self.make_op()
        for x in (None, torch.empty(1, 3584), torch.empty(1, 0, 3584)):
            with self.assertRaises(ValueError):
                attention18.prefill(x, op)
        op.n, op.biases = 3584, ()
        for wrong in (None, op):
            with self.assertRaises(ValueError):
                attention18.prefill(torch.empty(1, 52, 3584), wrong)


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                     "requires a Triton GPU")
class TestShortQKV18(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 2**30:
            self.skipTest("requires BF16 and room for the reference weights")
        self.generator = torch.Generator(device="cuda").manual_seed(1803)

    def random(self, *shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=self.generator)

    def make_op(self, mixed):
        weights = tuple(self.random(n, 3584).mul_(0.02) for n in SIZES)
        for w in weights:
            w.masked_fill_((w.view(torch.int16) & 0x7000) != 0x3000, 0.125)
            if mixed:
                w[0, 0], w[15, 73], w[16, 65], w[-1, -1] = -0., 2.5, 0., -3.
                w[32:48, 85] = 0.
        biases = tuple(self.random(n) for n in SIZES)
        op = attention15._Projection(weights, biases)
        self.assertEqual(bool(op.side_rows), mixed)
        return op, weights

    @torch.inference_mode()
    def test_exact_bias_partition_order_and_exceptions(self):
        for mixed in (False, True):
            op, weights = self.make_op(mixed)
            for m in (52, 64):
                with self.subTest(m=m, mixed=mixed):
                    x = self.random(1, m, 3584)
                    previous = op.prefill(x)
                    with patch.object(op, "materialize", side_effect=AssertionError), \
                            patch.object(op, "prefill", side_effect=AssertionError):
                        actual = attention18.prefill(x, op)
                    for y, old, w, b in zip(actual, previous, weights, op.biases, strict=True):
                        self.assertEqual(y.dtype, torch.bfloat16)
                        self.assertTrue(y.is_contiguous())
                        bits = y.view(torch.int16)
                        self.assertTrue(torch.equal(bits, old.view(torch.int16)))
                        self.assertTrue(torch.equal(bits, linear(x, w, b).view(torch.int16)))
            self.assertEqual((op.gemm_calls, op.restores, op.calls), (4, 0, 0))

    @torch.inference_mode()
    def test_validation_before_launch(self):
        op, _ = self.make_op(True)
        x = self.random(1, 52, 3584)
        with patch.object(attention15, "kernel", side_effect=AssertionError):
            for bad in (x.half(), x.expand(2, -1, -1), x[..., :-1]):
                with self.assertRaises(ValueError):
                    attention18.prefill(bad, op)
            with torch.enable_grad(), self.assertRaises(RuntimeError):
                attention18.prefill(x, op)
