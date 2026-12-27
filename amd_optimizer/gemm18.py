"""Wider on-chip reuse on long prompts and one-pass Down on short prompts."""
from functools import lru_cache

import torch

from . import gemm14, gemm17


# Two 128-row groups per long CTA. Retain the v17 column width so that
# reducing weight duplication doesn't introduce new input column tiles.
GATE = {False: gemm17.GATE[False], True: (128, 16, 8, 1)}
DOWN = {False: (64, 16, 4, 2), True: (128, 32, 8, 1)}


@lru_cache(maxsize=1)
def fused_down():
    global tl
    import triton
    import triton.language as tl

    _unpack = triton.jit(gemm17.unpack_bits)

    @triton.jit
    def _stripe18(X, W, P, S, side, block, a, b, total, split,
                  A: tl.constexpr, B: tl.constexpr, BOUNDARY: tl.constexpr, EX: tl.constexpr):
        # 256 adjacent K positions. Each uint32 lane carries part of eight
        # 12-bit values. A 64-column pair must stay on its original two chains.
        stride: tl.constexpr = 3584 * (18944 // 8)
        z = block * (3584 * 32)
        lo = tl.load(P + z)
        mid = tl.load(P + z + stride)
        hi = tl.load(P + z + 2 * stride)
        signs = tl.load(S + z // 2).to(tl.uint32) >> ((tl.arange(0, 32) // 16) * 8)[None, :]
        for i in tl.static_range(8):
            k = block * 256 + i * 32
            bits = _unpack(lo, mid, hi, signs, i)
            w = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
            if EX:
                mask = side[:, None] > 0
                raw = tl.load(W + k, mask=mask, other=0.)
                w = tl.where(mask, raw, w)
            x = tl.load(X + k)
            if i % 2 == 0:
                a = tl.dot(x, tl.trans(w), a)
            else:
                b = tl.dot(x, tl.trans(w), b)
                if BOUNDARY and i < 7:
                    # The old split-K kernel rounded each partial before
                    # _down9_merge summed it. Carry the suffix into the next part.
                    if split == (i + 1) // 2:
                        total += (a + b).to(tl.bfloat16).to(tl.float32)
                        a = tl.full((A, B), 0., tl.float32)
                        b = tl.full((A, B), 0., tl.float32)
        return a, b, total

    @triton.jit
    def _reduce18(X, W, P, S, side, A: tl.constexpr, B: tl.constexpr, EX: tl.constexpr):
        a = tl.full((A, B), 0., tl.float32)
        b = tl.full((A, B), 0., tl.float32)
        total = tl.full((A, B), 0., tl.float32)
        for part in range(9):
            # Eight 33-pair segments and a final 32-pair segment. Six of
            # the eight interior boundaries bisect a packed stripe.
            start = (part * 33 + 3) // 4
            end = tl.minimum((part + 1) * 33, 296)
            for block in tl.range(start, end // 4, disallow_acc_multi_buffer=True):
                a, b, total = _stripe18(X, W, P, S, side, block, a, b, total, 0, A, B, False, EX)
            if end % 4 != 0:
                a, b, total = _stripe18(X, W, P, S, side, end // 4, a, b, total,
                                         end % 4, A, B, True, EX)
            else:
                total += (a + b).to(tl.bfloat16).to(tl.float32)
                a = tl.full((A, B), 0., tl.float32)
                b = tl.full((A, B), 0., tl.float32)
        return total.to(tl.bfloat16)

    @triton.jit
    def _fused_down18(X, W, P, S, Bad, R, Y, M: tl.constexpr, A: tl.constexpr, B: tl.constexpr):
        tl.static_assert((M == 52 or M == 64) and A >= M and 3584 % B == 0)
        row = tl.arange(0, A)
        col = tl.program_id(0) * B + tl.arange(0, B)
        side = tl.load(Bad + col)
        t = tl.arange(0, 32)
        xp = X + tl.where(row < M, row, 0)[:, None] * 18944 + t[None, :]
        wp = W + (side[:, None] - 1) * 18944 + t[None, :]
        pp = P + col[:, None] * 32 + t[None, :]
        sp = S + col[:, None] * 16 + (t % 16)[None, :]
        if tl.max(side, 0) != 0:
            y = _reduce18(xp, wp, pp, sp, side, A, B, True)
        else:
            y = _reduce18(xp, wp, pp, sp, side, A, B, False)
        addr = row[:, None] * 3584 + col[None, :]
        r = tl.load(R + addr, mask=row[:, None] < M, other=0.)
        tl.store(Y + addr, r + y, mask=row[:, None] < M)

    return _fused_down18


def gate_up(x, op):
    m = gemm14._validate(x, op, "gate")
    a, b, warps, stages = GATE[m == 2033]
    y = x.new_empty((1, m, 18944))
    gemm17.kernels()[0][(gemm17.grid(m, a, b, 18944),)](
        x, *op.args, y, m, a, b, num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    return y


def down_residual(x, op, residual):
    m = gemm14._validate(x, op, "down")
    if (residual.shape != (1, m, 3584) or residual.dtype != x.dtype
            or residual.device != x.device or not residual.is_contiguous()
            or not residual.data_ptr() or residual.is_neg()):
        raise ValueError("invalid BF16 residual")
    long = m == 2033
    a, b, warps, stages = DOWN[long]
    y = torch.empty_like(residual)
    kernel = gemm17.kernels()[1] if long else fused_down()
    kernel[(gemm17.grid(m, a, b, 3584),)](
        x, *op.args, residual, y, m, a, b, num_warps=warps, num_stages=stages)
    return y
