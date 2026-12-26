"""Diagnostic only: one CTA along M for all 2033 tokens, using W @ X.T."""
import triton
import triton.language as tl


@triton.jit
def _once13(X, W, P, S, U, UP, US, Bad, R, Y, GATE: tl.constexpr):
    # Keep both FP32 chains in W @ X.T orientation across the K loop.
    # Only transpose at the store. Even exceptional tiles read the packed
    # planes once per group, then substitute the preserved BF16 rows.
    A: tl.constexpr = 2048
    K: tl.constexpr = 3584 if GATE else 18944
    N: tl.constexpr = 18944 if GATE else 3584
    p = tl.program_id(0)
    i = tl.arange(0, A)
    n = tl.arange(0, 16)
    j = p * 8 + n % 8 if GATE else p * 16 + n
    side = tl.load(Bad + j)
    raw = tl.where(n < 8, W, U) if GATE else W + tl.full((16,), 0, tl.int32)
    stripes = tl.where(n < 8, P, UP) if GATE else P
    tail = tl.where(n < 8, S, US) if GATE else S
    t = tl.arange(0, 32)
    wp = raw[:, None] + (side[:, None] - 1) * K + t[None, :]
    pp = (stripes + j * 96)[:, None] + t[None, :]
    sp = (tail + j * 16)[:, None] + (t // 2)[None, :]
    xp = X + tl.where(i < 2033, i, 0)[:, None] * K + t[None, :]
    total = tl.full((16, A), 0., tl.bfloat16)
    for part in range(1 if GATE else 5):
        start = 0 if GATE else part * 30
        count = 28 if GATE else tl.minimum(30, 148 - start)
        a = tl.full((16, A), 0., tl.float32)
        b = tl.full((16, A), 0., tl.float32)
        # Each partition starts at an even group. The two 128-column
        # halves share one tail, so carry its value across the odd step.
        pair = tl.full((16, 32), 0, tl.uint16)
        for step in tl.range(count, disallow_acc_multi_buffer=True):
            group = start + step
            z = group * (N * 96)
            lo = tl.load(pp + z)
            mid = tl.load(pp + z + 32)
            hi = tl.load(pp + z + 64)
            if step % 2 == 0:
                pair = tl.load(sp + (group // 2) * (N * 16))
            bits = pair >> ((t % 2) * 8 + (group % 2) * 4)[None, :]
            v = ((lo >> 12) & 7) | ((mid >> 9) & 56) | ((hi >> 6) & 448)
            fourth = v | ((bits << 9) & 0xe00) | ((bits << 12) & 0x8000) | 0x3000
            for h in tl.static_range(4):
                k = group * 128 + h * 32
                if h == 0:
                    code = (lo & 0x8fff) | 0x3000
                elif h == 1:
                    code = (mid & 0x8fff) | 0x3000
                elif h == 2:
                    code = (hi & 0x8fff) | 0x3000
                else:
                    code = fourth
                w = code.to(tl.uint16).to(tl.bfloat16, bitcast=True)
                mask = side[:, None] > 0
                w = tl.where(mask, tl.load(wp + k, mask=mask, other=0.), w)
                x = tl.load(xp + k)
                if h % 2 == 0:
                    a = tl.dot(w, tl.trans(x), a)
                else:
                    b = tl.dot(w, tl.trans(x), b)
        total = ((a + b) + total.to(tl.float32)).to(tl.bfloat16)

    if GATE:
        g, u = tl.split(tl.permute(tl.reshape(total, 2, 8, A), 2, 1, 0))
        gate = g.to(tl.float32)
        silu = (gate / (1. + tl.exp(-gate))).to(tl.bfloat16)
        cols = p * 8 + tl.arange(0, 8)
        tl.store(Y + i[:, None] * N + cols[None, :], silu.to(tl.float32) * u.to(tl.float32),
                 mask=i[:, None] < 2033)
    else:
        addr = i[:, None] * N + j[None, :]
        r = tl.load(R + addr, mask=i[:, None] < 2033, other=0.)
        tl.store(Y + addr, r + tl.trans(total), mask=i[:, None] < 2033)
