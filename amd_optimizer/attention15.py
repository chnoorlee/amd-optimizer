"""Separate K/V and sparse exceptions in packed Qwen attention prefill."""
from functools import lru_cache

import torch

from .attention13 import SIZES, _Projection as _Base, _check

SUPPORTED = frozenset((52, 64, 2033))
TILES = {False: (32, 32, 4, 2), True: (128, 64, 4, 1)}


def config(m, n, has_side):
    """Grid and compile parameters, shared by execution and offline checks."""
    a, b, warps, stages = TILES[m == 2033]
    rows = ((m + a - 1) // a) * (3584 // b)
    if n == 4608:
        c = a // 2 if m == 2033 else a
        rows += ((m + c - 1) // c) * (1024 // b)
    return (rows,), a, b, warps, stages


@lru_cache(maxsize=1)
def kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _bits(lo, mid, hi, signs, i: tl.constexpr):
        if i < 2:
            v = lo >> (12 * i)
        elif i == 2:
            v = (lo >> 24) | (mid << 8)
        elif i < 5:
            v = mid >> (12 * i - 32)
        elif i == 5:
            v = (mid >> 28) | (hi << 4)
        else:
            v = hi >> (12 * i - 64)
        u = (v & 4095) | 0x3000 | ((signs << (15 - i)) & 0x8000)
        return u.to(tl.uint16).to(tl.bfloat16, bitcast=True)

    @triton.jit
    def _part(X, W, P, Signs, side, row, col, start, count: tl.constexpr,
              N: tl.constexpr, A: tl.constexpr, B: tl.constexpr, LONG: tl.constexpr, EX: tl.constexpr):
        # Consume one 16-lane operand per dot. The two FP32 chains alternate
        # at 32 columns on the long path. Combining dots changes BF16 bits.
        a = tl.full((A, B), 0., tl.float32)
        b = tl.full((A, B), 0., tl.float32)
        t = tl.arange(0, 16)
        ip = X + row[:, None] * 3584 + t[None, :]
        wp = W + (side[:, None] - 1) * 3584 + t[None, :]
        pp = P + col[:, None] * 16 + t[None, :]
        sp = Signs + col[:, None] * 8 + (t // 2)[None, :]
        stride: tl.constexpr = N * (3584 // 8)
        for block in tl.range(start, start + count, disallow_acc_multi_buffer=True):
            z = block * (N * 16)
            lo = tl.load(pp + z)
            mid = tl.load(pp + z + stride)
            hi = tl.load(pp + z + 2 * stride)
            sign16 = tl.load(sp + z // 2).to(tl.uint32)
            signs = sign16 >> ((t % 2) * 8)[None, :]
            for j in tl.static_range(8):
                w = _bits(lo, mid, hi, signs, j)
                k = block * 128 + j * 16
                if EX:
                    mask = side[:, None] > 0
                    raw = tl.load(wp + k, mask=mask, other=0.)
                    w = tl.where(mask, raw, w)
                x = tl.load(ip + k)
                if LONG and j % 4 >= 2:
                    b = tl.dot(x, tl.trans(w), b)
                else:
                    a = tl.dot(x, tl.trans(w), a)
        return a, b

    @triton.jit
    def _compute(X, W, P, Signs, side, r, col, bias,
                 M: tl.constexpr, N: tl.constexpr, A: tl.constexpr, B: tl.constexpr,
                 KV: tl.constexpr, EX: tl.constexpr):
        # Match the partition boundaries, intermediate BF16 rounding and
        # bias order of the baseline for these three prompt lengths only.
        if M == 2033:
            stop: tl.constexpr = 14 if KV else 28
            a, b = _part(X, W, P, Signs, side, r, col, 0, stop, N, A, B, True, EX)
            if KV:
                prior = (a + b).to(tl.bfloat16)
                a, b = _part(X, W, P, Signs, side, r, col, 14, 14, N, A, B, True, EX)
            if N == 4608:
                a += bias[None, :]
            val = a + b
            if KV:
                val = prior.to(tl.float32) + val
            return val
        else:
            parts: tl.constexpr = 14 if KV else 2
            blocks: tl.constexpr = 2 if KV else 14
            total = tl.full((A, B), 0., tl.float32)
            for part in range(parts):
                a, _ = _part(X, W, P, Signs, side, r, col, part * blocks, blocks,
                             N, A, B, False, EX)
                if N == 4608 and not KV:
                    if part == parts - 1:
                        a += bias[None, :]
                    total = total.to(tl.bfloat16).to(tl.float32) + a
                else:
                    total += a.to(tl.bfloat16).to(tl.float32)
            if KV:
                total = total.to(tl.bfloat16).to(tl.float32) + bias[None, :]
            return total

    @triton.jit
    def _tile(X, W, P, Signs, Bad, Bias, Y, start, row,
              M: tl.constexpr, N: tl.constexpr, A: tl.constexpr, B: tl.constexpr,
              HAS: tl.constexpr, KV: tl.constexpr):
        col = start + tl.arange(0, B)
        side = tl.load(Bad + col)
        r = tl.where(row < M, row, 0)
        width: tl.constexpr = 512 if KV else 3584
        out = col % width
        if N == 4608:
            bias = tl.load(Bias + out).to(tl.float32)
        else:
            bias = tl.full((B,), 0., tl.float32)
        # Only the exception tile reads raw rows. The row table applies to
        # pairs of rows, so a mixed tile still needs its per-row mask.
        if HAS and (tl.max(side, axis=0) > 0):
            val = _compute(X, W, P, Signs, side, r, col, bias, M, N, A, B, KV, True)
        else:
            val = _compute(X, W, P, Signs, side, r, col, bias, M, N, A, B, KV, False)
        tl.store(Y + row[:, None] * width + out[None, :], val, mask=row[:, None] < M)

    @triton.jit
    def _attention_mm15(X, W, P, Signs, Bad, BQ, BK, BV, YQ, YK, YV,
                        M: tl.constexpr, N: tl.constexpr, A: tl.constexpr, B: tl.constexpr,
                        HAS: tl.constexpr):
        pid = tl.program_id(0)
        tiles: tl.constexpr = (M + A - 1) // A
        first: tl.constexpr = 3584 // B * tiles
        # K/V must retain a rounded half-sum while finishing the dot.
        # Halve the row tile there only, without a second kernel launch.
        if N == 4608:
            if pid >= first:
                C: tl.constexpr = A // 2 if M == 2033 else A
                steps: tl.constexpr = (M + C - 1) // C
                row_kv = (pid - first) % steps * C + tl.arange(0, C)
                col_kv = 3584 + (pid - first) // steps * B
                bias = tl.where(col_kv < 4096, BK, BV)
                dest = tl.where(col_kv < 4096, YK, YV)
                _tile(X, W, P, Signs, Bad, bias, dest, col_kv, row_kv, M, N, C, B, HAS, True)
                return
        row = pid % tiles * A + tl.arange(0, A)
        start = pid // tiles * B
        _tile(X, W, P, Signs, Bad, BQ, YQ, start, row, M, N, A, B, HAS, False)

    return _attention_mm15


class _Projection(_Base):
    def __init__(self, weights, biases):
        super().__init__(weights, biases)
        self.gemm_calls = 0

    def prefill(self, x):
        if (x.ndim != 3 or x.size(1) not in SUPPORTED or x.data_ptr() % 16
                or any(b.data_ptr() % 16 for b in self.biases)):
            return super().prefill(x)
        self._validate()
        m = x.size(1)
        _check(x, (1, m, 3584), self.device)
        w, p, signs, side = self.args
        q = x.new_empty((1, m, 3584))
        if self.biases:
            out = (q, x.new_empty((1, m, 512)), x.new_empty((1, m, 512)))
        else:
            out = (q, q, q)
        has = bool(self.side_rows)
        grid, a, b, warps, stages = config(m, self.n, has)
        kernel()[grid](x, w, p, signs.view(torch.uint16), side, *(self.biases or out), *out,
                       m, self.n, a, b, has, num_warps=warps, num_stages=stages,
                       enable_fp_fusion=False)
        self.gemm_calls += 1
        return out if self.biases else q


def convert(attn):
    """Consume one private attention layer only after checking all four matrices."""
    if not torch.is_inference_mode_enabled() or attn.training:
        raise RuntimeError("requires frozen inference")
    qkv = (attn.q_proj, attn.k_proj, attn.v_proj)
    out = attn.o_proj
    device = qkv[0].weight.device
    if device.type != "cuda" or torch.cuda.current_device() != device.index or out.bias is not None:
        raise ValueError("expected Qwen2.5-7B projections on the active GPU")
    for module, n in zip((*qkv, out), (*SIZES, 3584), strict=True):
        _check(module.weight, (n, 3584), device)
        if module is not out:
            _check(module.bias, (n,), device)
    joint = _Projection(tuple(m.weight for m in qkv), tuple(m.bias for m in qkv))
    project = _Projection((out.weight,), ())
    for module in (*qkv, out):
        module.weight = torch.nn.Parameter(module.weight.new_empty(0), requires_grad=False)
    return joint, project
