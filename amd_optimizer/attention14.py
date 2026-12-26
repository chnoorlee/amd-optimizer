"""Packed Qwen attention prefill with v13's single-copy storage and decode."""
from functools import lru_cache

import torch

from .attention13 import SIZES, _Projection as _Base, _check

SUPPORTED = frozenset((52, 64, 2033))
TILES = {False: (32, 32, 4, 2), True: (128, 64, 4, 1)}


@lru_cache(maxsize=1)
def kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _attention_mm14(X, W, P, Signs, Bad, BQ, BK, BV, YQ, YK, YV,
                        M: tl.constexpr, N: tl.constexpr, A: tl.constexpr, B: tl.constexpr):
        pid = tl.program_id(0)
        tiles: tl.constexpr = tl.cdiv(M, A)
        row = pid % tiles * A + tl.arange(0, A)
        start = pid // tiles * B
        col = start + tl.arange(0, B)
        kv = start >= 3584
        if N == 4608:
            if kv:
                bias = tl.load(tl.where(start < 4096, BK, BV) + col % 512).to(tl.float32)
            else:
                bias = tl.load(BQ + col).to(tl.float32)
        side = tl.load(Bad + col)
        t = tl.arange(0, 16)
        ip = X + tl.where(row < M, row, 0)[:, None] * 3584 + t[None, :]
        wp = W + (side[:, None] - 1) * 3584 + t[None, :]
        pp = P + col[:, None] * 16 + t[None, :]
        sp = Signs + col[:, None] * 8 + (t // 2)[None, :]
        stride: tl.constexpr = N * (3584 // 8)
        # Partition boundaries and bias placement reproduce the native BF16
        # kernels for the measured shapes. Long Q/O use two FP32 chains,
        # alternating 32-column chunks. Long K/V also round at K=1792.
        if M == 2033:
            parts = tl.where(kv, 2, 1)
            blocks = tl.where(kv, 14, 28)
        else:
            parts = tl.where(kv, 14, 2)
            blocks = tl.where(kv, 2, 14)

        total = tl.full((A, B), 0., tl.float32)
        for part in range(parts):
            a = tl.full((A, B), 0., tl.float32)
            b = tl.full((A, B), 0., tl.float32)
            for block in tl.range(part * blocks, (part + 1) * blocks,
                                  disallow_acc_multi_buffer=True):
                z = block * (N * 16)
                lo = tl.load(pp + z)
                mid = tl.load(pp + z + stride)
                hi = tl.load(pp + z + 2 * stride)
                # Paired sign bytes preserve the 16-bit MMA operand order.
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
                    mask = side[:, None] > 0
                    raw = tl.load(wp + k, mask=mask, other=0.)
                    w = tl.where(mask, raw, w)
                    x = tl.load(ip + k)
                    if M == 2033 and i % 4 >= 2:
                        b = tl.dot(x, tl.trans(w), b)
                    else:
                        a = tl.dot(x, tl.trans(w), a)
            if M == 2033:
                if N == 4608:
                    if part == parts - 1:
                        a += bias[None, :]
                total = total.to(tl.bfloat16).to(tl.float32) + (a + b)
            elif N == 4608:
                # Short K/V round every partial, add in FP32 and round once
                # before bias. Short Q adds bias to the final partition.
                if kv:
                    total += a.to(tl.bfloat16).to(tl.float32)
                else:
                    if part == parts - 1:
                        a += bias[None, :]
                    total = total.to(tl.bfloat16).to(tl.float32) + a
            else:
                total += a.to(tl.bfloat16).to(tl.float32)

        if N == 4608:
            if kv:
                yp = tl.where(start < 4096, YK, YV)
                if M != 2033:
                    val = total.to(tl.bfloat16).to(tl.float32) + bias[None, :]
                else:
                    val = total
                dest = yp + row[:, None] * 512 + (col % 512)[None, :]
            else:
                val = total
                dest = YQ + row[:, None] * 3584 + col[None, :]
        else:
            val = total
            dest = YQ + row[:, None] * 3584 + col[None, :]
        tl.store(dest, val, mask=row[:, None] < M)

    return _attention_mm14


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
        a, b, warps, stages = TILES[m == 2033]
        grid = (((m + a - 1) // a) * (self.n // b),)
        kernel()[grid](x, w, p, signs.view(torch.uint16), side, *(self.biases or out), *out,
                       m, self.n, a, b, num_warps=warps, num_stages=stages, enable_fp_fusion=False)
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
