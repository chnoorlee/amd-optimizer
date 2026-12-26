"""Long-prefill BF16 Down GEMM and residual for a fixed Qwen2.5-7B shape."""
from functools import lru_cache

import torch

TILE = (64, 128, 8, 4, 3)


@lru_cache(maxsize=1)
def kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _down11(X, W, R, Y, A: tl.constexpr, B: tl.constexpr, G: tl.constexpr):
        pid = tl.program_id(0)
        span: tl.constexpr = 3584 // B * G
        i = (pid // span * G + pid % G) * A + tl.arange(0, A)
        j = pid % span // G * B + tl.arange(0, B)
        m = tl.where(i < 2033, i, 0)
        total = tl.full((A, B), 0.0, tl.bfloat16)
        t = tl.arange(0, 32)
        xp = X + m[:, None] * 18944 + t[None, :]
        wp = W + j[:, None] * 18944 + t[None, :]

        # Four partitions of 3840, then a tail of 3584. Round the running
        # sum after each partition, matching the tested native GEMM.
        for part in range(5):
            count = tl.minimum(60, 296 - part * 60)
            x = xp + part * 3840
            w = wp + part * 3840
            a = tl.full((A, B), 0.0, tl.float32)
            b = tl.full((A, B), 0.0, tl.float32)
            # Even and odd 32-column stripes use independent accumulators.
            # The loop has even length, so the last swap restores their order.
            for k in tl.range(2 * count, loop_unroll_factor=2):
                a, b = b, tl.dot(tl.load(x), tl.trans(tl.load(w)), a)
                x += 32
                w += 32
            total = (total.to(tl.float32) + (a + b)).to(tl.bfloat16)
        addr = i[:, None] * 3584 + j[None, :]
        r = tl.load(R + addr, mask=i[:, None] < 2033, other=0)
        tl.store(Y + addr, r + total, mask=i[:, None] < 2033)

    return _down11


def down_residual(x, weight, residual):
    """Add the skip connection only after rounding the full projection to BF16."""
    if (x.shape != (1, 2033, 18944) or weight.shape != (3584, 18944)
            or residual.shape != (1, 2033, 3584) or torch.is_grad_enabled()
            or not x.is_cuda or torch.cuda.current_device() != x.device.index
            or any(t.device != x.device or t.dtype != torch.bfloat16 or t.is_neg()
                   or not t.is_contiguous() or not t.data_ptr() for t in (x, weight, residual))):
        raise ValueError("expected contiguous BF16 Qwen inputs on the active GPU, inference only")
    a, b, g, warps, stages = TILE
    y = torch.empty_like(residual)
    kernel()[((2048 // a) * (3584 // b),)](
        x, weight, residual, y, a, b, g, num_warps=warps, num_stages=stages,
    )
    return y
