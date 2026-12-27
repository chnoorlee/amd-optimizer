"""Fuse short Qwen O projection and residual using v15 single-copy storage."""
from functools import lru_cache

import torch

from . import attention15
from .attention13 import _check


# A single tile covers the entire prompt, so each weight feeds all its tokens.
SHORT = (52, 64)
TILE = (64, 16, 4, 2)
OPTIONS = dict(num_warps=TILE[2], num_stages=TILE[3], enable_fp_fusion=False)


@lru_cache(maxsize=1)
def kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _attention_o17(X, W, P, Signs, Bad, R, Y, M: tl.constexpr,
                       A: tl.constexpr, B: tl.constexpr, HAS: tl.constexpr):
        tl.static_assert(M <= A and 3584 % B == 0)
        row = tl.arange(0, A)
        col = tl.program_id(0) * B + tl.arange(0, B)
        t = tl.arange(0, 16)
        xp = X + tl.where(row < M, row, 0)[:, None] * 3584 + t[None, :]
        pp = P + col[:, None] * 16 + t[None, :]
        sp = Signs + col[:, None] * 8 + (t // 2)[None, :]
        stride: tl.constexpr = 3584 * (3584 // 8)
        if HAS:
            side = tl.load(Bad + col)
            wp = W + (side[:, None] - 1) * 3584 + t[None, :]

        # Short O rounds both K=1792 partials to BF16 before combining them.
        total = tl.full((A, B), 0., tl.float32)
        for part in range(2):
            acc = tl.full((A, B), 0., tl.float32)
            for block in tl.range(part * 14, (part + 1) * 14, disallow_acc_multi_buffer=True):
                z = block * (3584 * 16)
                lo = tl.load(pp + z)
                mid = tl.load(pp + z + stride)
                hi = tl.load(pp + z + 2 * stride)
                sign16 = tl.load(sp + z // 2).to(tl.uint32)
                signs = sign16 >> ((t % 2) * 8)[None, :]
                for i in tl.static_range(8):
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
                    w = u.to(tl.uint16).to(tl.bfloat16, bitcast=True)
                    k = block * 128 + i * 16
                    if HAS:
                        mask = side[:, None] > 0
                        raw = tl.load(wp + k, mask=mask, other=0.)
                        w = tl.where(mask, raw, w)
                    x = tl.load(xp + k)
                    acc = tl.dot(x, tl.trans(w), acc)
            total += acc.to(tl.bfloat16).to(tl.float32)

        # Reproduce the BF16 tensor that was formerly stored before the add.
        addr = row[:, None] * 3584 + col[None, :]
        valid = row[:, None] < M
        r = tl.load(R + addr, mask=valid, other=0.)
        tl.store(Y + addr, r.to(tl.float32) + total.to(tl.bfloat16).to(tl.float32), mask=valid)

    return _attention_o17


def add_out(x, op, residual):
    """Project attention output, then add a BF16 residual without an intermediate store."""
    if not isinstance(op, attention15._Projection) or op.n != 3584 or op.biases:
        raise ValueError("expected a packed v15 attention output projection")
    if not isinstance(x, torch.Tensor) or x.ndim != 3 or x.size(1) < 1:
        raise ValueError("expected one nonempty prompt")
    m = x.size(1)
    _check(residual, (1, m, 3584), op.device)
    if m not in SHORT or x.data_ptr() % 16 or residual.data_ptr() % 16:
        return residual + op.prefill(x)
    op._validate()
    _check(x, (1, m, 3584), op.device)
    w, p, signs, side = op.args
    y = torch.empty_like(residual)
    a, b = TILE[:2]
    kernel()[(3584 // b,)](x, w, p, signs.view(torch.uint16), side, residual, y,
                           m, a, b, bool(op.side_rows), **OPTIONS)
    op.gemm_calls += 1
    return y
