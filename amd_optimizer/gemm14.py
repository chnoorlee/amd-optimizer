"""Fuse MLP projections from 12-bit magnitudes and paired lane signs in registers."""
from functools import lru_cache

import torch

from . import qwen_down9
from .decode14 import Projection

SUPPORTED = frozenset((52, 64, 2033))
# M, projected N per CTA, warps, stages
GATE = {False: (64, 16, 4, 1), True: (256, 16, 4, 1)}
DOWN = {False: (64, 16, 2, 1), True: (128, 64, 4, 1)}


@lru_cache(maxsize=1)
def kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _lane14(a, b, c, signs, i: tl.constexpr):
        if i < 2:
            v = a >> (12 * i)
        elif i == 2:
            v = (a >> 24) | (b << 8)
        elif i < 5:
            v = b >> (12 * i - 32)
        elif i == 5:
            v = (b >> 28) | (c << 4)
        else:
            v = c >> (12 * i - 64)
        u = (v & 4095) | 0x3000 | ((signs << (15 - i)) & 0x8000)
        return u.to(tl.uint16).to(tl.bfloat16, bitcast=True)

    @triton.jit
    def _mul14(X, P, S, W, side, part, A: tl.constexpr, B: tl.constexpr,
               GATE_OP: tl.constexpr, LONG: tl.constexpr, EX: tl.constexpr):
        N: tl.constexpr = 18944 if GATE_OP else 3584
        K: tl.constexpr = 3584 if GATE_OP else 18944
        STRIDE: tl.constexpr = N * K // 8
        if GATE_OP and LONG:
            start = 0
            count = 14
        elif GATE_OP:
            start = part * 3
            count = tl.minimum(3, 14 - start)
        elif LONG:
            start = part * 15
            count = tl.minimum(15, 74 - start)
        else:
            # Nine partial sums of 33, ..., 33, 32 pairs of 32 columns.
            start = part * 33 // 4
            count = 9 - (part == 8).to(tl.int32)

        a = tl.full((A, B), 0., tl.float32)
        b = tl.full((A, B), 0., tl.float32)
        # Two 32-column dots at a time on exceptional tiles limit live raw
        # operands. Regular tiles reuse the three words for all eight dots.
        STEPS: tl.constexpr = 4 if EX else 1
        for step in tl.range(count * STEPS, disallow_acc_multi_buffer=True):
            block = step // STEPS
            z = (start + block) * (N * 32)
            if EX:
                offset = (step % 4) * 24
                word = offset // 32
                shift = offset % 32
                low = tl.load(P + z + word * STRIDE)
                high = tl.load(P + z + tl.minimum(word + 1, 2) * STRIDE)
                carry = (high << ((32 - shift) % 32)) & tl.where(shift == 0, 0, -1).to(tl.uint32)
                lo = (low >> shift) | carry
                mid = lo
                hi = lo
            else:
                lo = tl.load(P + z)
                mid = tl.load(P + z + STRIDE)
                hi = tl.load(P + z + 2 * STRIDE)
            # Each uint16 holds lane t in the low byte and lane t+16 in
            # the high byte. Read contiguous half-stripes to keep the MMA
            # operand width at two in Triton 3.4 and avoid byte gathers.
            sign16 = tl.load(S + z // 2).to(tl.uint32)
            signs = sign16 >> ((tl.arange(0, 32) // 16) * 8 + (step % STEPS) * 2)[None, :]
            for i in tl.static_range(8 // STEPS):
                k = start * 256 + step * (256 // STEPS) + i * 32
                w = _lane14(lo, mid, hi, signs, i)
                if EX:
                    mask = side[:, None] > 0
                    raw = tl.load(W + k, mask=mask, other=0)
                    w = tl.where(mask, raw, w)
                if not GATE_OP and not LONG:
                    # Skip overlapping 64-wide pairs on a partition boundary.
                    pair = step * (4 // STEPS) + i // 2 - part % 4
                    x = tl.load(X + k, mask=(pair >= 0) & (pair < 33), other=0.)
                else:
                    x = tl.load(X + k)
                if (GATE_OP and not LONG) or i % 2 == 0:
                    a = tl.dot(x, tl.trans(w), a)
                else:
                    b = tl.dot(x, tl.trans(w), b)
        if GATE_OP and not LONG:
            return a
        else:
            return a + b

    @triton.jit
    def _mma_gate14(X, W, P, S, U, UP, US, Bad, Y, M: tl.constexpr, A: tl.constexpr,
                    B: tl.constexpr):
        p = tl.program_id(0)
        tiles: tl.constexpr = tl.cdiv(M, A)
        i = p % tiles * A + tl.arange(0, A)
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
        xp = X + tl.where(i < M, i, 0)[:, None] * 3584 + t[None, :]
        total = tl.full((A, 2 * B), 0., tl.bfloat16)
        for part in range(1 if M == 2033 else 5):
            if tl.max(side, 0) != 0:
                val = _mul14(xp, pp, sp, wp, side, part, A, 2 * B, True, M == 2033, True)
            else:
                val = _mul14(xp, pp, sp, wp, side, part, A, 2 * B, True, M == 2033, False)
            total = (val + total.to(tl.float32)).to(tl.bfloat16)
        g, u = tl.split(tl.permute(tl.reshape(total, A, 2, B), 0, 2, 1))
        gate = g.to(tl.float32)
        silu = (gate / (1. + tl.exp(-gate))).to(tl.bfloat16)
        cols = p // tiles * B + tl.arange(0, B)
        tl.store(Y + i[:, None] * 18944 + cols[None, :], silu.to(tl.float32) * u.to(tl.float32),
                 mask=i[:, None] < M)

    @triton.jit
    def _mma_down14(X, W, P, S, Bad, R, Y, M: tl.constexpr, A: tl.constexpr,
                    B: tl.constexpr):
        p = tl.program_id(0)
        tiles: tl.constexpr = tl.cdiv(M, A)
        i = p % tiles * A + tl.arange(0, A)
        j = p // tiles * B + tl.arange(0, B)
        t = tl.arange(0, 32)
        side = tl.load(Bad + j)
        wp = W + (side[:, None] - 1) * 18944 + t[None, :]
        off = j[:, None] * 32 + t[None, :]
        so = j[:, None] * 16 + (t % 16)[None, :]
        xp = X + tl.where(i < M, i, 0)[:, None] * 18944 + t[None, :]
        total = tl.full((A, B), 0., tl.bfloat16)
        # Select the exception path once, before walking the five long
        # partitions. Raw pointers are then dead in the common inner loop.
        if tl.max(side, 0) != 0:
            for h in range(5 if M == 2033 else 1):
                part = h if M == 2033 else tl.program_id(1)
                val = _mul14(xp, P + off, S + so, wp, side, part, A, B, False, M == 2033, True)
                total = (total.to(tl.float32) + val).to(tl.bfloat16)
        else:
            for h in range(5 if M == 2033 else 1):
                part = h if M == 2033 else tl.program_id(1)
                val = _mul14(xp, P + off, S + so, wp, side, part, A, B, False, M == 2033, False)
                total = (total.to(tl.float32) + val).to(tl.bfloat16)
        addr = i[:, None] * 3584 + j[None, :]
        if M == 2033:
            r = tl.load(R + addr, mask=i[:, None] < M, other=0.)
            tl.store(Y + addr, r + total, mask=i[:, None] < M)
        else:
            tl.store(Y + tl.program_id(1) * M * 3584 + addr, total, mask=i[:, None] < M)

    return _mma_gate14, _mma_down14


def _validate(x, op, kind):
    if not isinstance(op, Projection) or op.kind != kind:
        raise ValueError("expected a packed Qwen MLP projection")
    op._validate()
    if (x.ndim != 3 or x.size(1) not in SUPPORTED or x.shape != (1, x.size(1), op.shape[1])
            or x.dtype != torch.bfloat16 or x.device != op.device or not x.is_contiguous()
            or not x.data_ptr() or x.is_neg()):
        raise ValueError("expected one contiguous BF16 prompt of length 52, 64 or 2033")
    return x.size(1)


def gate_up(x, op):
    m = _validate(x, op, "gate")
    a, b, warps, stages = GATE[m == 2033]
    y = x.new_empty((1, m, 18944))
    kernels()[0][(((m + a - 1) // a) * (18944 // b),)](
        x, *op.args, y, m, a, b, num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    return y


def down_residual(x, op, residual):
    m = _validate(x, op, "down")
    if (residual.shape != (1, m, 3584) or residual.dtype != x.dtype
            or residual.device != x.device or not residual.is_contiguous()
            or not residual.data_ptr() or residual.is_neg()):
        raise ValueError("invalid BF16 residual")
    a, b, warps, stages = DOWN[m == 2033]
    y = torch.empty_like(residual)
    parts = y if m == 2033 else y.new_empty((9, m, 3584))
    kernels()[1][(((m + a - 1) // a) * (3584 // b), 1 if m == 2033 else 9)](
        x, *op.args, residual, parts, m, a, b, num_warps=warps, num_stages=stages)
    if m != 2033:
        qwen_down9.kernels()[2][(m * 14,)](parts, residual, y, m, 256, num_warps=2)
    return y
