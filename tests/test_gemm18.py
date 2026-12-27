"""Geometry, segment boundaries and conditional bitwise checks on a real GPU."""
import unittest
from unittest.mock import MagicMock, Mock, patch

import torch

from amd_optimizer import gemm16, gemm17, gemm18
from amd_optimizer.decode14 import Projection

if __package__:
    from . import test_gemm17 as previous
else:
    import test_gemm17 as previous


class TestLaunch18(unittest.TestCase):
    def test_long_reuse_and_no_split_workspace(self):
        for m in previous.LENGTHS:
            long = m == 2033
            for kind, n, k, layout in (("gate", 18944, 3584, gemm18.GATE),
                                       ("down", 3584, 18944, gemm18.DOWN)):
                with self.subTest(m=m, kind=kind):
                    a, b, warps, stages = layout[long]
                    blocks = (8 if long else 1) * (n // b)
                    if long:
                        old = (gemm17.GATE if kind == "gate" else gemm17.DOWN)[True]
                        self.assertEqual((a, b), (2 * old[0], old[1]))
                        self.assertEqual(2 * blocks, gemm17.grid(m, *old[:2], n))
                    x = torch.empty(1, m, k, dtype=torch.bfloat16)
                    op = Mock(spec=Projection)
                    op.kind, op.shape, op.device = kind, (n, k), x.device
                    op.args = (None,) * (7 if kind == "gate" else 4)
                    gate, down, fused = (MagicMock() for _ in range(3))
                    with (patch.object(gemm17, "kernels", return_value=(gate, down)),
                          patch.object(gemm18, "fused_down", return_value=fused),
                          patch.object(gemm17.qwen_down9, "kernels", side_effect=AssertionError),
                          patch.object(gemm16, "_stage", side_effect=AssertionError)):
                        if kind == "gate":
                            y = gemm18.gate_up(x, op)
                            kernel = gate
                        else:
                            residual = x.new_empty((1, m, n))
                            y = gemm18.down_residual(x, op, residual)
                            kernel = down if long else fused
                            self.assertNotEqual(y.data_ptr(), residual.data_ptr())
                    for launch in (gate, down, fused):
                        if launch is not kernel:
                            launch.__getitem__.assert_not_called()
                    kernel.__getitem__.assert_called_once_with((blocks,))
                    call = kernel.__getitem__.return_value.call_args
                    self.assertEqual(call.args[-3:], (m, a, b))
                    self.assertIs(call.args[-4], y)
                    self.assertEqual(call.kwargs["num_warps"], warps)
                    self.assertEqual(call.kwargs["num_stages"], stages)
                    self.assertEqual(y.shape, (1, m, n))
                    op.materialize.assert_not_called()

    def test_split_stripes(self):
        # v17 intersects 9 K segments with packed 256-wide stripes.
        # v18 assigns each stripe once and carries the suffix over a boundary.
        segments, blocks, current = [], [], []
        for part in range(9):
            end = min(33 * (part + 1), 296)
            for block in range((part * 33 + 3) // 4, (end + 3) // 4):
                blocks.append(block)
                for i in range(4):
                    current.append(block * 4 + i)
                    if block * 4 + i + 1 == end:
                        segments.append(current)
                        current = []
        self.assertEqual(blocks, list(range(74)))
        self.assertFalse(current)
        self.assertEqual(segments, [list(range(i, min(i + 33, 296))) for i in range(0, 296, 33)])

    def test_invalid_residual(self):
        x = torch.empty(1, 52, 18944, dtype=torch.bfloat16)
        op = Mock(spec=Projection)
        op.kind, op.shape, op.device = "down", (3584, 18944), x.device
        for r in (x.new_empty((1, 52, 1)), torch.empty(1, 52, 3584),
                  x.new_empty((1, 3584, 52)).transpose(1, 2)):
            with self.assertRaises(ValueError):
                gemm18.down_residual(x, op, r)


class TestOnChip18(previous.TestOnChip17):
    # The v17 fixtures include exceptional rows, every K boundary and the tail.
    test_validation = None

    def check_output(self, op, x, dense, *extra):
        fn = "gate_up" if op.kind == "gate" else "down_residual"
        with (patch.object(op, "materialize", side_effect=AssertionError("full matrix restore")),
              patch.object(gemm16, "_stage", side_effect=AssertionError("BF16 strip staging"))):
            old = getattr(gemm17, fn)(x, op, *extra)
            new = getattr(gemm18, fn)(x, op, *extra)
        self.assert_bits(new, old)
        self.assert_bits(new, dense)
