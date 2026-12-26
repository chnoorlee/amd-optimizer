"""Prefill BF16 Down projection with the residual added after BF16 rounding.

The K partition and rounding points follow the specific native algorithms
observed on Henry. Verify exact outputs before opting in on another stack.
"""

from functools import lru_cache

import torch

SUPPORTED = frozenset({52, 64, 2033})


@lru_cache(maxsize=1)
def kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _down9(X, W, R, Y, M: tl.constexpr, A: tl.constexpr, B: tl.constexpr,
               G: tl.constexpr):
        # Five sequential K partitions. The running sum rounds to BF16
        # after addition of each FP32 partition, before the residual.
        pid = tl.program_id(0)
        nb: tl.constexpr = 3584 // B
        start = pid // (nb * G) * G
        group = tl.minimum(G, tl.cdiv(M, A) - start)
        row = (start + pid % (nb * G) % group) * A + tl.arange(0, A)
        col = pid % (nb * G) // group * B + tl.arange(0, B)
        src_row = tl.where(row < M, row, 0)
        total = tl.full((A, B), 0.0, tl.bfloat16)
        t = tl.arange(0, 32)
        addr = row[:, None] * 3584 + col[None, :]
        for part in range(5):
            offset = part * 3840
            tiles = tl.minimum(60, 296 - part * 60)
            x = X + src_row[:, None] * 18944 + t[None, :] + offset
            w = W + col[:, None] * 18944 + t[None, :] + offset
            a = tl.full((A, B), 0.0, tl.float32)
            b = tl.full((A, B), 0.0, tl.float32)
            for k in range(tiles):
                a = tl.dot(tl.load(x), tl.trans(tl.load(w)), a)
                b = tl.dot(tl.load(x + 32), tl.trans(tl.load(w + 32)), b)
                x += 64
                w += 64
            total = (total.to(tl.float32) + (a + b)).to(tl.bfloat16)
        residual = tl.load(R + addr, mask=row[:, None] < M, other=0)
        tl.store(Y + addr, residual + total, mask=row[:, None] < M)

    @triton.jit
    def _down9_split(X, W, P, M: tl.constexpr, A: tl.constexpr, B: tl.constexpr):
        # The short shapes use nine independent rounded partial matrices.
        # Batch two 32-column streams to preserve their accumulation order.
        part = tl.program_id(0)
        row = tl.arange(0, A)
        col = tl.program_id(1) * B + tl.arange(0, B)
        t = tl.arange(0, 64)
        src_row = tl.where(row < M, row, 0)
        x = X + src_row[:, None] * 18944 + t[None, :] + part * 2112
        w = W + col[:, None] * 18944 + t[None, :] + part * 2112
        ab = tl.full((2, A, B), 0.0, tl.float32)
        for k in range(33 - (part == 8).to(tl.int32)):
            xx = tl.permute(tl.reshape(tl.load(x), A, 2, 32), 1, 0, 2)
            ww = tl.permute(tl.reshape(tl.load(w), B, 2, 32), 1, 2, 0)
            ab = tl.dot(xx, ww, ab)
            x += 64
            w += 64
        a, b = tl.split(tl.permute(ab, 1, 2, 0))
        target = P + part * M * 3584 + row[:, None] * 3584 + col[None, :]
        tl.store(target, a + b, mask=row[:, None] < M)

    @triton.jit
    def _down9_merge(P, R, Y, M: tl.constexpr, B: tl.constexpr):
        offset = tl.program_id(0) * B + tl.arange(0, B)
        acc = tl.full((B,), 0.0, tl.float32)
        for i in tl.static_range(9):
            acc += tl.load(P + i * M * 3584 + offset).to(tl.float32)
        residual = tl.load(R + offset)
        tl.store(Y + offset, residual + acc.to(tl.bfloat16))

    return _down9, _down9_split, _down9_merge


def down_residual(x, weight, residual):
    """Return residual + linear(x, weight) for a checked prefill shape."""
    if x.ndim != 3 or x.size(1) not in SUPPORTED:
        raise ValueError("unsupported prefill length")
    m = x.size(1)
    if (
        x.shape != (1, m, 18944)
        or weight.shape != (3584, 18944)
        or residual.shape != (1, m, 3584)
        or torch.is_grad_enabled()
        or not x.is_cuda
        or x.device.index != torch.cuda.current_device()
        or any(t.device != x.device or t.dtype != torch.bfloat16
               or not t.is_contiguous() or t.is_neg() for t in (x, weight, residual))
    ):
        raise ValueError("expected contiguous BF16 Qwen inputs on the active GPU, inference only")
    long, split, merge = kernels()
    out = torch.empty_like(residual)
    if m == 2033:
        long[(16 * 56,)](x, weight, residual, out, m, 128, 64, 8, num_warps=4, num_stages=3)
    else:
        parts = torch.empty((9, m, 3584), dtype=x.dtype, device=x.device)
        split[(9, 112)](x, weight, parts, m, 64, 32, num_warps=2, num_stages=5)
        merge[(m * 14,)](parts, residual, out, m, 256, num_warps=2)
    return out
