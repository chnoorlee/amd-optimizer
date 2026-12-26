"""Qwen2.5 2033-token prefill. Fuse both projections into one wide MMA tile."""
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _gate11(X, Gate, Up, Y, A: tl.constexpr, B: tl.constexpr, G: tl.constexpr,
                M: tl.constexpr):
        pid = tl.program_id(0)
        # The 2033 tokens are rounded up to 2048. Every group is full.
        i = (pid // (G * (18944 // B)) * G + pid % G) * A + tl.arange(0, A)
        j = pid // G % (18944 // B) * B + tl.arange(0, B)
        xi = tl.where(i < M, i, 0)

        # Form two adjacent N tiles in registers. The input weights stay separate.
        n = tl.arange(0, 2 * B)
        t = tl.arange(0, 32)
        other = n // B
        offset = n % B
        cols = pid // G % (18944 // B) * B + offset
        wp = tl.where(other == 0, Gate + cols * 3584, Up + cols * 3584)
        weights = tl.multiple_of(wp, 16)[:, None] + t[None, :]
        xp = X + xi[:, None] * 3584 + t[None, :]
        # Independent even/odd 32-wide K streams match the reference GEMM.
        a = tl.full((A, 2 * B), 0., tl.float32)
        b = tl.full((A, 2 * B), 0., tl.float32)
        for k in tl.range(56, loop_unroll_factor=1, disallow_acc_multi_buffer=True):
            a = tl.dot(tl.load(xp), tl.trans(tl.load(weights)), a)
            b = tl.dot(tl.load(xp + 32), tl.trans(tl.load(weights + 32)), b)
            xp += 64
            weights += 64
        ab = (a + b).to(tl.bfloat16)
        left, right = tl.split(tl.permute(tl.reshape(ab, A, 2, B), 0, 2, 1))
        g = left.to(tl.float32)
        u = right.to(tl.float32)
        silu = (g / (1. + tl.exp(-g))).to(tl.bfloat16)
        tl.store(Y + i[:, None] * 18944 + j[None, :], silu.to(tl.float32) * u,
                 mask=i[:, None] < M)

    return _gate11


TILE = (128, 32, 4, 2, 16)


def gate_up(x, gate, up):
    """Fused BF16 projection pair and activation for one long prompt."""
    if (torch.is_grad_enabled() or x.shape != (1, 2033, 3584)
            or gate.shape != (18944, 3584) or up.shape != gate.shape
            or not x.is_cuda or torch.cuda.current_device() != x.device.index
            or any(t.device != x.device or t.dtype != torch.bfloat16 or t.is_neg()
                   or not t.is_contiguous() or not t.data_ptr() or t.data_ptr() % 32
                   for t in (x, gate, up))):
        raise ValueError("expected aligned BF16 Qwen2.5 2033-token inputs on active GPU")
    a, b, w, s, group = TILE
    y = x.new_empty((1, 2033, 18944))
    kernel()[(2048 // a * (18944 // b),)](
        x, gate, up, y, a, b, group, 2033,
        num_warps=w, num_stages=s, enable_fp_fusion=False,
    )
    return y
