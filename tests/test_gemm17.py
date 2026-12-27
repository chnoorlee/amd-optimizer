"""Validate on-chip weight reuse, launch geometry and BF16 output bits."""
import importlib.util
import unittest
from unittest.mock import MagicMock, Mock, patch

import torch
from torch.nn import functional as F

from amd_optimizer import gemm16, gemm17
from amd_optimizer.decode14 import Projection


LENGTHS = (52, 64, 2033)


class TestPackedFields(unittest.TestCase):
    def test_all_regular_bits_in_all_lanes(self):
        # An independent bit stream covers every magnitude/sign combination
        # at all eight positions, including both cross-word boundaries.
        for x in range(8192):
            fields = [(x + 977 * i) % 8192 for i in range(8)]
            signs = sum((v >> 12) << i for i, v in enumerate(fields))
            stream = sum((v & 4095) << (12 * i) for i, v in enumerate(fields))
            words = [(stream >> shift) & 0xffffffff for shift in (0, 32, 64)]
            for i, value in enumerate(fields):
                expected = 0x3000 | (value & 4095) | ((value >> 12) << 15)
                self.assertEqual(gemm17.unpack_bits(*words, signs, i), expected)
                half = i // 4
                a, b, sign = gemm17.align_half(words[half], words[half + 1], signs, half)
                self.assertEqual(gemm17.unpack_bits(a, b, b, sign, i % 4), expected)


class TestLaunch17(unittest.TestCase):
    def test_production_grids(self):
        # Exercise the actual launch wrappers on CPU without importing Triton.
        for m in LENGTHS:
            for kind, n, k, layout in (("gate", 18944, 3584, gemm17.GATE),
                                       ("down", 3584, 18944, gemm17.DOWN)):
                with self.subTest(kind=kind, m=m):
                    long = m == 2033
                    a, b, warps, depth = layout[long]
                    self.assertEqual(a, 64)
                    self.assertIn(b, (16, 32))
                    self.assertEqual(n % b, 0)
                    # 2033 tokens occupy fifteen full 128-row CTAs plus 113 rows.
                    blocks = (16 if long else 1) * (n // b)
                    self.assertEqual(gemm17.grid(m, a, b, n), blocks)
                    x = torch.empty(1, m, k, dtype=torch.bfloat16, device="cpu")
                    op = Mock(spec=Projection)
                    op.kind, op.shape, op.device = kind, (n, k), x.device
                    op.args = (None,) * (7 if kind == "gate" else 4)
                    gate, down, merge = MagicMock(), MagicMock(), MagicMock()
                    with (patch.object(gemm17, "kernels", return_value=(gate, down)),
                          patch.object(gemm17.qwen_down9, "kernels", return_value=(None, None, merge)),
                          patch.object(gemm16, "_stage", side_effect=AssertionError)):
                        if kind == "gate":
                            y = gemm17.gate_up(x, op)
                            gate.__getitem__.assert_called_once_with((blocks,))
                            down.__getitem__.assert_not_called()
                            call = gate.__getitem__.return_value.call_args
                            self.assertIs(call.kwargs["enable_fp_fusion"], False)
                        else:
                            y = gemm17.down_residual(x, op, x.new_empty((1, m, n)))
                            down.__getitem__.assert_called_once_with((blocks, 1 if long else 9))
                            gate.__getitem__.assert_not_called()
                            call = down.__getitem__.return_value.call_args
                        if kind == "down" and not long:
                            merge.__getitem__.assert_called_once_with((m * 14,))
                        else:
                            merge.__getitem__.assert_not_called()
                    self.assertEqual(call.args[-3:], (m, a, b))
                    self.assertEqual(call.kwargs["num_warps"], warps)
                    self.assertEqual(call.kwargs["num_stages"], depth)
                    self.assertEqual(y.shape, (1, m, n))
                    op.materialize.assert_not_called()


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                     "requires a Triton GPU")
class TestOnChip17(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_bf16_supported() or torch.cuda.mem_get_info()[0] < 3 * 2**30:
            self.skipTest("requires BF16 and room for dense and packed weights")
        self.generator = torch.Generator(device="cuda").manual_seed(170413)

    def sample(self, *shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=self.generator)

    def regular(self, rows, width):
        w = self.sample(rows, width).mul_(0.02)
        w.masked_fill_((w.view(torch.int16) & 0x7000) != 0x3000, 0.125)
        return w

    def assert_bits(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(expected.dtype, torch.bfloat16)
        mismatch = actual.view(torch.int16) != expected.view(torch.int16)
        self.assertEqual(mismatch.count_nonzero().item(), 0)

    def check_output(self, op, x, dense, *extra):
        fn = "gate_up" if op.kind == "gate" else "down_residual"
        with patch.object(op, "materialize", side_effect=AssertionError("full matrix restore")):
            old = getattr(gemm16, fn)(x, op, *extra)
            with patch.object(gemm16, "_stage", side_effect=AssertionError("BF16 strip staging")):
                new = getattr(gemm17, fn)(x, op, *extra)
        self.assert_bits(new, old)
        self.assert_bits(new, dense)

    @torch.inference_mode()
    def test_gate_up(self):
        gate, up = (self.regular(18944, 3584) for _ in range(2))
        for mixed in (False, True):
            if mixed:
                # Either projection can mark both rows of a Gate/Up pair.
                gate[0, 0] = -0.0
                up[15, 255:257] = 2.0
                gate[32, 767:769] = -2.0
                up[-1, -1] = 0.0
            op = Projection("gate", gate, up)
            self.assertEqual(op.side_rows, 4 if mixed else 0)
            for m in LENGTHS:
                with self.subTest(m=m, mixed=mixed):
                    x = self.sample(1, m, 3584)
                    expected = F.silu(F.linear(x, gate)) * F.linear(x, up)
                    self.check_output(op, x, expected)

    @torch.inference_mode()
    def test_down_residual(self):
        down = self.regular(3584, 18944)
        boundaries = [*range(2112, 18944, 2112), *range(3840, 18944, 3840)]
        for mixed in (False, True):
            if mixed:
                down[0, 0] = -0.0
                # Touch both sides of each short and long split-K rounding point.
                for row, k in enumerate(boundaries, start=1):
                    down[2 * row + 1, k - 1:k + 1] = -2.0
                down[-1, -1] = 0.0
            op = Projection("down", down)
            self.assertEqual(op.side_rows, 2 * (len(boundaries) + 2) if mixed else 0)
            for m in LENGTHS:
                with self.subTest(m=m, mixed=mixed):
                    x = self.sample(1, m, 18944)
                    r = self.sample(1, m, 3584)
                    original = r.clone()
                    self.check_output(op, x, F.linear(x, down) + r, r)
                    self.assert_bits(r, original)

    @torch.inference_mode()
    def test_validation(self):
        w = torch.full((3584, 18944), 0.02, dtype=torch.bfloat16, device="cuda")
        g = w.T.contiguous()
        gate, down = Projection("gate", g, g), Projection("down", w)
        x, r = self.sample(1, 64, 18944), self.sample(1, 64, 3584)

        def invalid(t):
            strided = t.new_empty((1, t.size(2), 64)).transpose(1, 2)
            return (t[0], t[:, :-1], t[..., :-1], t.expand(2, -1, -1), strided, t.half(), t.cpu())

        for bad in invalid(r):
            with self.assertRaises(ValueError):
                gemm17.gate_up(bad, gate)
            with self.assertRaises(ValueError):
                gemm17.down_residual(x, down, bad)
        for bad in invalid(x):
            with self.assertRaises(ValueError):
                gemm17.down_residual(bad, down, r)
        with self.assertRaises(ValueError):
            gemm17.gate_up(r, down)
        with self.assertRaises(ValueError):
            gemm17.down_residual(x, gate, r)
        with torch.enable_grad(), self.assertRaises(RuntimeError):
            gemm17.gate_up(r, gate)
        with torch.enable_grad(), self.assertRaises(RuntimeError):
            gemm17.down_residual(x, down, r)
