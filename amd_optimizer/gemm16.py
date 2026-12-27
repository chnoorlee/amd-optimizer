"""Share one transient strip of decoded BF16 weights across long prompt tiles."""
from functools import lru_cache

import torch

from . import gemm14

GATE_CHUNK = 2368
DOWN_CHUNK = 896
# Rows of X, projected columns per tile, warps, pipeline depth.
GATE = (128, 32, 4, 2)
DOWN = (64, 128, 4, 3)
SHORT_GATE = (64, 16, 4, 2)
SHORT_DOWN = (64, 32, 4, 1)


@lru_cache(maxsize=1)
def kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _stage16(W, P, S, U, UP, US, Bad, T, start, N: tl.constexpr, K: tl.constexpr,
                 C: tl.constexpr, R: tl.constexpr):
        # One program writes R contiguous strips of 256 weights per row.
        pid = tl.program_id(0)
        slot = tl.program_id(1)
        block = pid // (C // R)
        row = pid % (C // R) * R + tl.arange(0, R)
        j = start + row
        t = tl.arange(0, 32)
        side = tl.load(Bad + j)
        off = (block * N + j)[:, None] * 32 + t[None, :]
        base = tl.where(slot == 0, P, UP)
        signs = tl.where(slot == 0, S, US)
        raw = tl.where(slot == 0, W, U)
        a = tl.load(base + off)
        b = tl.load(base + off + N * (K // 8))
        c = tl.load(base + off + N * (K // 4))
        s = tl.load(signs + (block * N + j)[:, None] * 16 + (t % 16)[None, :])
        sign = s.to(tl.uint32) >> (t // 16 * 8)[None, :]
        dst = T + (row + slot * C)[:, None] * K + block * 256 + t[None, :]
        src = raw + (side - 1)[:, None] * K + block * 256 + t[None, :]
        for i in tl.static_range(8):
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
            bits = (v & 4095) | 0x3000 | ((sign << (15 - i)) & 0x8000)
            w = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
            other = tl.load(src + i * 32, mask=side[:, None] > 0, other=0.)
            tl.store(dst + i * 32, tl.where(side[:, None] > 0, other, w))

    @triton.jit
    def _pairs16(X, T, first, count, A: tl.constexpr, B: tl.constexpr):
        a = tl.full((A, B), 0., tl.float32)
        b = tl.full((A, B), 0., tl.float32)
        # Preserve the two independent FP32 chains of the reference GEMM.
        for pair in tl.range(first, first + count, disallow_acc_multi_buffer=True):
            x0 = tl.load(X + pair * 64)
            w0 = tl.load(T + pair * 64)
            x1 = tl.load(X + pair * 64 + 32)
            w1 = tl.load(T + pair * 64 + 32)
            a = tl.dot(x0, tl.trans(w0), a)
            b = tl.dot(x1, tl.trans(w1), b)
        return a + b

    @triton.jit
    def _mma_gate16(X, T, Y, start, C: tl.constexpr, A: tl.constexpr, B: tl.constexpr):
        p = tl.program_id(0)
        tiles: tl.constexpr = tl.cdiv(2033, A)
        i = p % tiles * A + tl.arange(0, A)
        col = p // tiles * B
        n = tl.arange(0, 2 * B)
        j = col + n % B + n // B * C
        t = tl.arange(0, 32)
        xp = X + tl.where(i < 2033, i, 0)[:, None] * 3584 + t[None, :]
        tp = T + j[:, None] * 3584 + t[None, :]
        val = _pairs16(xp, tp, 0, 56, A, 2 * B)
        total = val.to(tl.bfloat16)
        gate, up = tl.split(tl.permute(tl.reshape(total, A, 2, B), 0, 2, 1))
        g = gate.to(tl.float32)
        silu = (g / (1. + tl.exp(-g))).to(tl.bfloat16)
        out = start + col + tl.arange(0, B)
        tl.store(Y + i[:, None] * 18944 + out[None, :], silu.to(tl.float32) * up.to(tl.float32),
                 mask=i[:, None] < 2033)

    @triton.jit
    def _mma_down16(X, T, R, Y, start, A: tl.constexpr, B: tl.constexpr):
        p = tl.program_id(0)
        tiles: tl.constexpr = tl.cdiv(2033, A)
        i = p % tiles * A + tl.arange(0, A)
        j = p // tiles * B + tl.arange(0, B)
        t = tl.arange(0, 32)
        xp = X + tl.where(i < 2033, i, 0)[:, None] * 18944 + t[None, :]
        tp = T + j[:, None] * 18944 + t[None, :]
        total = tl.full((A, B), 0., tl.bfloat16)
        for part in range(5):
            first = part * 60
            val = _pairs16(xp, tp, first, tl.minimum(60, 296 - first), A, B)
            total = (total.to(tl.float32) + val).to(tl.bfloat16)
        addr = i[:, None] * 3584 + start + j[None, :]
        r = tl.load(R + addr, mask=i[:, None] < 2033, other=0.)
        tl.store(Y + addr, total + r, mask=i[:, None] < 2033)

    return _stage16, _mma_gate16, _mma_down16


def _stage(op, scratch, start):
    n, k = op.shape
    gate = op.kind == "gate"
    chunk = scratch.size(0) // (2 if gate else 1)
    rows = 16
    args = op.args if gate else (*op.args[:3], *op.args)
    return kernels()[0][(chunk // rows * (k // 256), 2 if gate else 1)](
        *args, scratch, start, n, k, chunk, rows, num_warps=4)


def gate_up(x, op):
    m = gemm14._validate(x, op, "gate")
    y = x.new_empty((1, m, 18944))
    if m != 2033:
        a, b, warps, stages = SHORT_GATE
        gemm14.kernels()[0][(18944 // b,)](
            x, *op.args, y, m, a, b, num_warps=warps, num_stages=stages, enable_fp_fusion=False)
        return y
    a, b, warps, stages = GATE
    scratch = x.new_empty((2 * GATE_CHUNK, 3584))
    grid = ((2048 // a) * (GATE_CHUNK // b),)
    for start in range(0, 18944, GATE_CHUNK):
        _stage(op, scratch, start)
        kernels()[1][grid](x, scratch, y, start, GATE_CHUNK, a, b,
                           num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    return y


def down_residual(x, op, residual):
    m = gemm14._validate(x, op, "down")
    if (residual.shape != (1, m, 3584) or residual.dtype != x.dtype
            or residual.device != x.device or not residual.is_contiguous()
            or not residual.data_ptr() or residual.is_neg()):
        raise ValueError("invalid BF16 residual")
    y = torch.empty_like(residual)
    if m != 2033:
        a, b, warps, stages = SHORT_DOWN
        parts = y.new_empty((9, m, 3584))
        gemm14.kernels()[1][(3584 // b, 9)](
            x, *op.args, residual, parts, m, a, b, num_warps=warps, num_stages=stages)
        gemm14.qwen_down9.kernels()[2][(m * 14,)](parts, residual, y, m, 256, num_warps=2)
        return y
    a, b, warps, stages = DOWN
    scratch = x.new_empty((DOWN_CHUNK, 18944))
    grid = ((2048 // a) * (DOWN_CHUNK // b),)
    for start in range(0, 3584, DOWN_CHUNK):
        _stage(op, scratch, start)
        kernels()[2][grid](x, scratch, residual, y, start, a, b,
                           num_warps=warps, num_stages=stages)
    return y
