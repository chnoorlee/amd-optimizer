"""Unpack each MLP operand once for two token tiles in the same program."""
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from . import gemm14, qwen_down9

if TYPE_CHECKING:
    import triton.language as tl


def align_half(u, v, signs, half):
    """Align the two 48-bit windows of the 96-bit magnitude stream."""
    shift = half * 16
    low = (u >> shift) | ((v & 65535) * half << 16)
    return low, v >> shift, signs >> (half * 4)


def unpack_bits(lo, mid, hi, signs, i: "tl.constexpr"):
    """A 12-bit field from three unsigned planes and its separate sign."""
    if i < 2:
        value = lo >> (12 * i)
    elif i == 2:
        value = (lo >> 24) | (mid << 8)
    elif i < 5:
        value = mid >> (12 * i - 32)
    elif i == 5:
        value = (mid >> 28) | (hi << 4)
    else:
        value = hi >> (12 * i - 64)
    return (value & 4095) | 0x3000 | ((signs << (15 - i)) & 0x8000)


# Rows per sub-tile, columns per projection, warps, pipeline depth.
GATE = {False: (64, 16, 4, 2), True: (64, 16, 4, 2)}
DOWN = {False: (64, 32, 4, 1), True: (64, 32, 4, 2)}


@lru_cache(maxsize=1)
def kernels():
    global tl
    import triton
    import triton.language as tl

    _align = triton.jit(align_half)
    _unpack = triton.jit(unpack_bits)

    @triton.jit
    def _part17(X0, X1, P, S, W, side, part, A: tl.constexpr, B: tl.constexpr,
                GATE_OP: tl.constexpr, LONG: tl.constexpr, EX: tl.constexpr):
        N: tl.constexpr = 18944 if GATE_OP else 3584
        K: tl.constexpr = 3584 if GATE_OP else 18944
        STRIDE: tl.constexpr = N * (K // 8)
        # Measure the bounds in 64-wide pairs. The short Down projection
        # starts at an arbitrary pair, including inside a packed word.
        if GATE_OP and LONG:
            first = 0
            count = 56
        elif GATE_OP:
            first = part * 12
            count = tl.minimum(12, 56 - first)
        elif LONG:
            first = part * 60
            count = tl.minimum(60, 296 - first)
        else:
            first = part * 33
            count = 33 - (part == 8).to(tl.int32)

        a0 = tl.full((A, B), 0., tl.float32)
        b0 = tl.full((A, B), 0., tl.float32)
        a1 = tl.full((A, B), 0., tl.float32)
        b1 = tl.full((A, B), 0., tl.float32)
        # Stream aligned half-stripes to bound the live MMA operands.
        # Short Down has 33-pair partitions. Load whole stripes there,
        # masking the pairs that straddle each partition boundary.
        FIELDS: tl.constexpr = 4 if (LONG or GATE_OP) else 8
        PAIRS: tl.constexpr = FIELDS // 2
        for step in tl.range(first // PAIRS, (first + count + PAIRS - 1) // PAIRS,
                             disallow_acc_multi_buffer=True):
            block = step // (8 // FIELDS)
            z = block * (N * 32)
            sign16 = tl.load(S + z // 2).to(tl.uint32)
            signs = sign16 >> ((tl.arange(0, 32) // 16) * 8)[None, :]
            if FIELDS == 4:
                half = step % 2
                # 48 bits start at bit 0 of plane 0 or bit 16 of plane 1.
                u = tl.load(P + z + half * STRIDE)
                v = tl.load(P + z + (half + 1) * STRIDE)
                lo, mid, signs = _align(u, v, signs, half)
                hi = mid
            else:
                lo = tl.load(P + z)
                mid = tl.load(P + z + STRIDE)
                hi = tl.load(P + z + 2 * STRIDE)
            for i in tl.static_range(FIELDS):
                bits = _unpack(lo, mid, hi, signs, i)
                w = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
                k = (step * FIELDS + i) * 32
                if EX:
                    mask = side[:, None] > 0
                    raw = tl.load(W + k, mask=mask, other=0.)
                    w = tl.where(mask, raw, w)
                # Keep the decoded right operand live for both dots, without
                # crossing a kernel boundary or communicating between CTAs.
                wt = tl.trans(w)
                if not LONG and not GATE_OP:
                    pair = block * 4 + i // 2
                    x0 = tl.load(X0 + k, mask=(pair >= first) & (pair < first + count), other=0.)
                else:
                    x0 = tl.load(X0 + k)
                if i % 2 == 0 or (GATE_OP and not LONG):
                    a0 = tl.dot(x0, wt, a0)
                    if LONG:
                        a1 = tl.dot(tl.load(X1 + k), wt, a1)
                else:
                    b0 = tl.dot(x0, wt, b0)
                    if LONG:
                        b1 = tl.dot(tl.load(X1 + k), wt, b1)
        if LONG:
            return a0 + b0, a1 + b1
        elif GATE_OP:
            return a0, a1
        else:
            return a0 + b0, a1

    @triton.jit
    def _project17(X, P, S, W, side, row, M: tl.constexpr, A: tl.constexpr,
                   B: tl.constexpr, GATE_OP: tl.constexpr, EX: tl.constexpr):
        LONG: tl.constexpr = M == 2033
        K: tl.constexpr = 3584 if GATE_OP else 18944
        t = tl.arange(0, 32)
        x0 = X + tl.where(row < M, row, 0)[:, None] * K + t[None, :]
        x1 = X + tl.where(row + A < M, row + A, 0)[:, None] * K + t[None, :]
        y0 = tl.full((A, B), 0., tl.bfloat16)
        y1 = tl.full((A, B), 0., tl.bfloat16)
        for h in range(5 if GATE_OP != LONG else 1):
            part = tl.program_id(1) if not GATE_OP and not LONG else h
            f0, f1 = _part17(x0, x1, P, S, W, side, part, A, B, GATE_OP, LONG, EX)
            y0 = (y0.to(tl.float32) + f0).to(tl.bfloat16)
            if LONG:
                y1 = (y1.to(tl.float32) + f1).to(tl.bfloat16)
        return y0, y1

    @triton.jit
    def _store_gate17(Y, row, col, total, M: tl.constexpr, A: tl.constexpr, B: tl.constexpr):
        g, u = tl.split(tl.permute(tl.reshape(total, A, 2, B), 0, 2, 1))
        gate = g.to(tl.float32)
        silu = (gate / (1. + tl.exp(-gate))).to(tl.bfloat16)
        addr = row[:, None] * 18944 + col[None, :]
        tl.store(Y + addr, silu.to(tl.float32) * u.to(tl.float32), mask=row[:, None] < M)

    @triton.jit
    def _mma_gate17(X, W, P, S, U, UP, US, Bad, Y, M: tl.constexpr, A: tl.constexpr, B: tl.constexpr):
        p = tl.program_id(0)
        height: tl.constexpr = 2 * A if M == 2033 else A
        tiles: tl.constexpr = tl.cdiv(M, height)
        row = p % tiles * height + tl.arange(0, A)
        n = tl.arange(0, 2 * B)
        j = p // tiles * B + n % B
        t = tl.arange(0, 32)
        side = tl.load(Bad + j)
        wp = tl.where(n < B, W, U) + (side - 1) * 3584
        pp = tl.where(n < B, P, UP) + j * 32
        sp = tl.where(n < B, S, US) + j * 16
        wp = tl.multiple_of(wp, 8)[:, None] + t[None, :]
        pp = tl.multiple_of(pp, 4)[:, None] + t[None, :]
        sp = tl.multiple_of(sp, 8)[:, None] + (t % 16)[None, :]
        if tl.max(side, 0) != 0:
            v0, v1 = _project17(X, pp, sp, wp, side, row, M, A, 2 * B, True, True)
        else:
            v0, v1 = _project17(X, pp, sp, wp, side, row, M, A, 2 * B, True, False)
        col = p // tiles * B + tl.arange(0, B)
        _store_gate17(Y, row, col, v0, M, A, B)
        if M == 2033:
            _store_gate17(Y, row + A, col, v1, M, A, B)

    @triton.jit
    def _mma_down17(X, W, P, S, Bad, R, Y, M: tl.constexpr, A: tl.constexpr, B: tl.constexpr):
        p = tl.program_id(0)
        height: tl.constexpr = 2 * A if M == 2033 else A
        tiles: tl.constexpr = tl.cdiv(M, height)
        row = p % tiles * height + tl.arange(0, A)
        j = p // tiles * B + tl.arange(0, B)
        t = tl.arange(0, 32)
        side = tl.load(Bad + j)
        wp = W + (side[:, None] - 1) * 18944 + t[None, :]
        pp = P + j[:, None] * 32 + t[None, :]
        sp = S + j[:, None] * 16 + (t % 16)[None, :]
        if tl.max(side, 0) != 0:
            v0, v1 = _project17(X, pp, sp, wp, side, row, M, A, B, False, True)
        else:
            v0, v1 = _project17(X, pp, sp, wp, side, row, M, A, B, False, False)
        addr = row[:, None] * 3584 + j[None, :]
        if M == 2033:
            r0 = tl.load(R + addr, mask=row[:, None] < M, other=0.)
            r1 = tl.load(R + addr + A * 3584, mask=row[:, None] + A < M, other=0.)
            tl.store(Y + addr, r0 + v0, mask=row[:, None] < M)
            tl.store(Y + addr + A * 3584, r1 + v1, mask=row[:, None] + A < M)
        else:
            tl.store(Y + tl.program_id(1) * M * 3584 + addr, v0, mask=row[:, None] < M)

    return _mma_gate17, _mma_down17


def grid(m, a, b, n):
    rows = 2 * a if m == 2033 else a
    return ((m + rows - 1) // rows) * (n // b)


def gate_up(x, op):
    m = gemm14._validate(x, op, "gate")
    a, b, warps, stages = GATE[m == 2033]
    y = x.new_empty((1, m, 18944))
    kernels()[0][(grid(m, a, b, 18944),)](
        x, *op.args, y, m, a, b, num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    return y


def down_residual(x, op, residual):
    m = gemm14._validate(x, op, "down")
    if (residual.shape != (1, m, 3584) or residual.dtype != x.dtype
            or residual.device != x.device or not residual.is_contiguous()
            or not residual.data_ptr() or residual.is_neg()):
        raise ValueError("invalid BF16 residual")
    a, b, warps, stages = DOWN[m == 2033]
    y = torch.empty_like(residual)
    parts = y if m == 2033 else y.new_empty((9, m, 3584))
    kernels()[1][(grid(m, a, b, 3584), 1 if m == 2033 else 9)](
        x, *op.args, residual, parts, m, a, b, num_warps=warps, num_stages=stages)
    if m != 2033:
        qwen_down9.kernels()[2][(m * 14,)](parts, residual, y, m, 256, num_warps=2)
    return y
