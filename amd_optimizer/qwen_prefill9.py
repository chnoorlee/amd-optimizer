"""Qwen2.5-7B prefill projection pair with an in-register BF16 SwiGLU epilogue."""

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _prefill_gate(X, Gate, Up, Y, M: tl.constexpr, A: tl.constexpr, B: tl.constexpr,
                      C: tl.constexpr, D: tl.constexpr, GROUP: tl.constexpr):
        p = tl.program_id(0)
        blocks = 18944 // B
        first = p // (blocks * GROUP) * GROUP
        rows = tl.minimum(GROUP, tl.cdiv(M, A) - first)
        local = p % (blocks * GROUP)
        i = (first + local % rows) * A + tl.arange(0, A)
        j = local // rows * B + tl.arange(0, B)
        xi = tl.where(i < M, i, 0)
        t = tl.arange(0, C)
        offset = j[:, None] * 3584 + t[None, :]
        # The native short GEMM has five sequential K partitions. Its BF16
        # boundary rounds the running sum, never a separately rounded addend.
        gs = tl.full((A, B), 0., tl.bfloat16)
        us = tl.full((A, B), 0., tl.bfloat16)
        for part in range(5 if M <= 64 else 1):
            xp = X + xi[:, None] * 3584 + t[None, :] + part * 768
            gp = Gate + offset + part * 768
            up = Up + offset + part * 768
            g0 = tl.full((A, B), 0., tl.float32)
            u0 = tl.full((A, B), 0., tl.float32)
            g1 = tl.full((A, B), 0., tl.float32)
            u1 = tl.full((A, B), 0., tl.float32)
            steps = tl.minimum(768 // C, (3584 - part * 768) // C) if M <= 64 else 56
            for k in range(steps):
                x = tl.load(xp)
                g0 = tl.dot(x, tl.trans(tl.load(gp)), g0)
                u0 = tl.dot(x, tl.trans(tl.load(up)), u0)
                if M > 64:
                    other = tl.load(xp + C)
                    g1 = tl.dot(other, tl.trans(tl.load(gp + C)), g1)
                    u1 = tl.dot(other, tl.trans(tl.load(up + C)), u1)
                xp += D * C
                gp += D * C
                up += D * C
            if M <= 64:
                gs = (g0 + gs.to(tl.float32)).to(tl.bfloat16)
                us = (u0 + us.to(tl.float32)).to(tl.bfloat16)
            else:
                gs = (g0 + g1).to(tl.bfloat16)
                us = (u0 + u1).to(tl.bfloat16)
        # Round at both boundaries used by linear, SiLU and multiplication.
        g = gs.to(tl.float32)
        u = us.to(tl.float32)
        silu = (g / (1. + tl.exp(-g))).to(tl.bfloat16)
        tl.store(Y + i[:, None] * 18944 + j[None, :], silu.to(tl.float32) * u,
                 mask=i[:, None] < M)

    return _prefill_gate


SUPPORTED = frozenset((52, 64, 2033))


def config(m):
    if m not in SUPPORTED:
        raise ValueError("unsupported prefill length")
    # rows, columns, reduction width, streams, row grouping, warps, stages
    return (128, 32, 32, 2, 8, 4, 2) if m == 2033 else (64, 32, 64, 1, 8, 4, 5)


def gate_up(x, gate, up):
    """Combine the two frozen BF16 projections and SwiGLU in one kernel."""
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[2] != 3584:
        raise ValueError("expected a single Qwen2.5-7B prefill")
    m = x.size(1)
    a, b, c, d, group, warps, stages = config(m)
    if (torch.is_grad_enabled() or not x.is_cuda or torch.cuda.current_device() != x.device.index
            or gate.shape != (18944, 3584) or up.shape != gate.shape
            or any(t.device != x.device or t.dtype != torch.bfloat16 or t.is_neg()
                   or not t.is_contiguous() or not t.data_ptr() for t in (x, gate, up))):
        raise ValueError("expected contiguous BF16 inputs on the active GPU in inference mode")
    y = x.new_empty((1, m, 18944))
    grid = (((m + a - 1) // a) * (18944 // b),)
    kernel()[grid](x, gate, up, y, m, a, b, c, d, group, num_warps=warps,
                   num_stages=stages, enable_fp_fusion=False)
    return y


class Prefill:
    """Enable only tested shapes. Keep the original arithmetic everywhere else."""

    def __init__(self, features):
        self.down = "down9" in features
        self.force_long = "force_long" in features
        self.calls = self.down_calls = 0

    def __call__(self, x, gate, up, down, residual, swiglu):
        from torch.nn.functional import linear
        from .qwen_down9 import down_residual

        m = x.size(1)
        if m in SUPPORTED:
            h = gate_up(x, gate, up)
            self.calls += 1
            if self.down and (m != 2033 or self.force_long):
                y = down_residual(h, down, residual)
                self.down_calls += 1
                return y
        else:
            h = swiglu(linear(x, gate), linear(x, up))
        return residual + linear(h, down)
