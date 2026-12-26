"""Lossless 32-lane BF16 stripes shared by Qwen MLP GEMM and GEMV.

Within each group of four stripes, three keep their sign and low 12 bits at
their natural positions. Their unused exponent bits hold the low nine bits
of the fourth stripe. One more nibble stores its sign and bits 9 through 11.
"""
from functools import lru_cache

import torch

from . import single11


@lru_cache(maxsize=1)
def kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _pack_stripes13(W, P, S, Bad, N: tl.constexpr, K: tl.constexpr):
        idx = tl.program_id(0) * 256 + tl.arange(0, 256)
        row = idx // 32 % N
        lane = idx % 32
        group = idx // (32 * N)
        w = W + row * K + group * 256 + lane
        bad = tl.full((256,), 0, tl.int32)
        bits = tl.full((256,), 0, tl.int32)
        for h in tl.static_range(2):
            p = P + ((2 * group + h) * N + row) * 96 + lane
            tail = tl.load(w + h * 128 + 96).to(tl.uint16, bitcast=True).to(tl.int32)
            bad = bad | ((tail & 0x7000) ^ 0x3000)
            nibble = ((tail >> 9) & 7) | ((tail >> 12) & 8)
            bits = bits | (nibble << (h * 4))
            for i in tl.static_range(3):
                v = tl.load(w + h * 128 + i * 32).to(tl.uint16, bitcast=True).to(tl.int32)
                bad = bad | ((v & 0x7000) ^ 0x3000)
                tl.store(p + i * 32, (v & 0x8FFF) | (((tail >> (3 * i)) & 7) << 12))
        tl.store(S + idx, bits)
        tl.atomic_or(Bad + row, 1, mask=bad != 0, sem="relaxed")

    @triton.jit
    def _read(P, off, byte, h: tl.constexpr):
        a = tl.load(P + off).to(tl.int32)
        b = tl.load(P + off + 32).to(tl.int32)
        c = tl.load(P + off + 64).to(tl.int32)
        nibble = byte >> (4 * h)
        d = ((a >> 12) & 7) | ((b >> 9) & 56) | ((c >> 6) & 448)
        d = d | ((nibble & 7) << 9) | ((nibble & 8) << 12)
        return (a, b, c, d)

    @triton.jit
    def _unpack(words, i: tl.constexpr):
        return ((words[i] & 0x8FFF) | 0x3000).to(tl.uint16).to(tl.bfloat16, bitcast=True)

    @triton.jit
    def _finish(acc, BM: tl.constexpr, S: tl.constexpr):
        for level in tl.static_range(5):
            halves = tl.reshape(acc, BM, 2, S >> (level + 1))
            lhs, rhs = tl.split(tl.permute(halves, 0, 2, 1))
            acc = lhs + rhs
        return tl.reshape(acc, BM).to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _accum(X, W, P, Tail, Up, UP, UTail, Bad, rows, N: tl.constexpr, K: tl.constexpr,
               S: tl.constexpr, BM: tl.constexpr, U: tl.constexpr, PAIR: tl.constexpr):
        lanes = tl.arange(0, S)
        acc = tl.full((BM, S), 0.0, tl.float32)
        up_acc = tl.full((BM, S), 0.0, tl.float32)
        offsets = tl.load(Bad + rows)
        # All rows of an exceptional tile have one-based indices in the side table.
        if tl.max(offsets, axis=0) != 0:
            for start in range(0, K, 8 * S):
                for i in tl.static_range(8):
                    col = start + i * S + lanes
                    x = tl.load(X + col).to(tl.float32)
                    off = (offsets[:, None] - 1) * K + col[None, :]
                    acc = x[None, :] * tl.load(W + off).to(tl.float32) + acc
                    if PAIR:
                        up_acc = x[None, :] * tl.load(Up + off).to(tl.float32) + up_acc
        else:
            for base in range(0, K // (S * 8), U):
                for j in tl.static_range(U):
                    group = base + j
                    idx = (group * N + rows[:, None]) * S + lanes[None, :]
                    byte = tl.load(Tail + idx).to(tl.int32)
                    if PAIR:
                        up_byte = tl.load(UTail + idx).to(tl.int32)
                    for h in tl.static_range(2):
                        off = ((2 * group + h) * N + rows[:, None]) * 96 + lanes[None, :]
                        words = _read(P, off, byte, h)
                        if PAIR:
                            up_words = _read(UP, off, up_byte, h)
                        for i in tl.static_range(4):
                            col = ((base + j) * 8 + h * 4 + i) * S + lanes
                            x = tl.load(X + col).to(tl.float32)
                            acc = x[None, :] * _unpack(words, i).to(tl.float32) + acc
                            if PAIR:
                                up_acc = x[None, :] * _unpack(up_words, i).to(tl.float32) + up_acc
        return acc, up_acc

    @triton.jit
    def _stripe_gate13(X, G, P, Tail, Up, UP, UTail, Bad, Y, BM: tl.constexpr, U: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        g, u = _accum(X, G, P, Tail, Up, UP, UTail, Bad, rows, 18944, 3584, 32, BM, U, True)
        gate = _finish(g, BM, 32)
        up = _finish(u, BM, 32)
        rounded = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16)
        tl.store(Y + rows, rounded.to(tl.float32) * up)

    @triton.jit
    def _stripe_down13(X, W, P, Tail, Bad, R, Y,
                        K: tl.constexpr, S: tl.constexpr, BM: tl.constexpr, U: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        acc, _ = _accum(X, W, P, Tail, W, P, Tail, Bad, rows, 3584, K, S, BM, U, False)
        projected = _finish(acc, BM, S)
        residual = tl.load(R + rows).to(tl.float32)
        tl.store(Y + rows, (residual + projected).to(tl.bfloat16))

    @triton.jit
    def _restore13(W, P, S, Bad, Out, N: tl.constexpr, K: tl.constexpr, T: tl.constexpr):
        idx = tl.program_id(0) * T + tl.arange(0, T)
        row = idx // 32 % N
        group = idx // (N * 32)
        col = group * 256 + idx % 32
        side = tl.load(Bad + row)
        byte = tl.load(S + idx).to(tl.int32)
        for h in tl.static_range(2):
            off = ((2 * group + h) * N + row) * 96 + idx % 32
            words = _read(P, off, byte, h)
            for i in tl.static_range(4):
                j = col + (4 * h + i) * 32
                val = _unpack(words, i).to(tl.uint16, bitcast=True)
                raw = tl.load(W + (side - 1) * K + j, mask=side > 0, other=0)
                tl.store(Out + row * K + j, tl.where(side > 0, raw.to(tl.uint16, bitcast=True), val))

    return _stripe_gate13, _stripe_down13, _pack_stripes13, _restore13


def _capture(weights, tile):
    """Retain all rows in each exceptional decode tile, shared across paired weights."""
    n, k = weights[0].shape
    flags = weights[0].new_zeros((n,), dtype=torch.int32)
    buffers = []
    for w in weights:
        planes = w.new_empty((n * k * 3 // 4,), dtype=torch.uint16)
        tails = w.new_empty((n * k // 8,), dtype=torch.uint8)
        kernels()[2][(tails.numel() // 256,)](w, planes, tails, flags, n, k, num_warps=4)
        buffers.append((planes, tails))
    selected = flags.view(-1, tile).any(dim=1).repeat_interleave(tile)
    rows = selected.nonzero().flatten()
    side = torch.zeros_like(flags)
    side[rows] = torch.arange(1, rows.numel() + 1, device=side.device, dtype=side.dtype)
    args = []
    for w, (planes, tails) in zip(weights, buffers, strict=True):
        table = w.index_select(0, rows) if rows.numel() else w.new_empty((1,))
        args.extend((table, planes, tails))
    return (*args, side), rows.numel()


class Projection:
    """Own only the packed buffers and compact exceptions after construction."""

    # Share dispatch only. The v12 GEMM must reject these incompatible buffers.
    _validate = single11.Projection._validate
    _decode = single11.Projection._decode

    def __init__(self, kind, *weights):
        import triton

        if kind not in ("gate", "down"):
            raise ValueError("requires gate or down")
        shape, num, self.lanes, bm, warps, u = single11._LAYOUT[kind]
        if (torch.is_grad_enabled() or len(weights) != num or any(
            w.shape != shape or w.dtype != torch.bfloat16 or not w.is_cuda
            or w.device.index != torch.cuda.current_device() or not w.is_contiguous()
            or not w.data_ptr() or w.is_neg() for w in weights
        )):
            raise ValueError("expected frozen contiguous BF16 weights on the active GPU")
        self.kind = kind
        self.device = weights[0].device
        self.shape = shape
        self.args, self.side_rows = _capture(weights, bm)
        self.packed_bytes = sum(t.nbytes for t in self.args)
        self.grid = (shape[0] // bm, 1, 1)
        self.options = dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)
        self.params = (bm, u) if kind == "gate" else (shape[1], self.lanes, bm, u)
        self.kernel = kernels()[0 if kind == "gate" else 1]
        self.run = None
        self.cache = triton.__version__.startswith("3.4.")
        self.calls = 0

    def materialize(self, slot=0):
        self._validate()
        if not (slot == 0 or (slot == 1 and self.kind == "gate")):
            raise ValueError("bad matrix slot")
        table, p, tails = self.args[3*slot:3*slot+3]
        out = table.new_empty(self.shape)
        kernels()[3][(tails.numel() // 256,)](
            table, p, tails, self.args[-1], out.view(torch.uint16),
            *self.shape, 256, num_warps=4,
        )
        return out
