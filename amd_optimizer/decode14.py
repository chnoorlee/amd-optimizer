"""MLP sign planes interleaved by half-warp for BF16 matrix multiplication."""
from functools import lru_cache

import torch

from . import single11


@lru_cache(maxsize=1)
def kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _read(Packed, Signs, off, stride: tl.constexpr):
        return (tl.load(Packed + off), tl.load(Packed + off + stride),
                tl.load(Packed + off + 2 * stride), tl.load(Signs + (off // 32) * 16 + off % 16).to(tl.uint32)
                >> (8 * ((off // 16) % 2)))

    @triton.jit
    def _unpack(words, i: tl.constexpr):
        a, b, c, sign = words
        if i < 2:
            bits = a >> (i * 12)
        elif i == 2:
            bits = (a >> 24) | (b << 8)
        elif i < 5:
            bits = b >> (i * 12 - 32)
        elif i == 5:
            bits = (b >> 28) | (c << 4)
        else:
            bits = c >> (i * 12 - 64)
        word = ((bits & 4095) << 16) | 0x30000000 | ((sign << (31 - i)) & 0x80000000)
        return word.to(tl.uint32).to(tl.float32, bitcast=True)

    @triton.jit
    def _finish(acc, BM: tl.constexpr, S: tl.constexpr):
        for level in tl.static_range(4 if S == 16 else 5):
            halves = tl.reshape(acc, BM, 2, S >> (level + 1))
            lhs, rhs = tl.split(tl.permute(halves, 0, 2, 1))
            acc = lhs + rhs
        return tl.reshape(acc, BM).to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _accum(X, W, P, Signs, Up, UP, USigns, Bad, rows, N: tl.constexpr, K: tl.constexpr,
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
                    off = ((base + j) * N + rows[:, None]) * S + lanes[None, :]
                    words = _read(P, Signs, off, N * (K // 8))
                    if PAIR:
                        up_words = _read(UP, USigns, off, N * (K // 8))
                    for i in tl.static_range(8):
                        x = tl.load(X + ((base + j) * 8 + i) * S + lanes).to(tl.float32)
                        acc = x[None, :] * _unpack(words, i) + acc
                        if PAIR:
                            up_acc = x[None, :] * _unpack(up_words, i) + up_acc
        return acc, up_acc

    @triton.jit
    def _pair_gate14(X, G, P, Signs, Up, UP, USigns, Bad, Y, BM: tl.constexpr, U: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        g, u = _accum(X, G, P, Signs, Up, UP, USigns, Bad, rows, 18944, 3584, 32, BM, U, True)
        gate = _finish(g, BM, 32)
        up = _finish(u, BM, 32)
        rounded = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16)
        tl.store(Y + rows, rounded.to(tl.float32) * up)

    @triton.jit
    def _pair_down14(X, W, P, Signs, Bad, R, Y,
                     K: tl.constexpr, S: tl.constexpr, BM: tl.constexpr, U: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        acc, _ = _accum(X, W, P, Signs, W, P, Signs, Bad, rows, 3584, K, S, BM, U, False)
        projected = _finish(acc, BM, S)
        residual = tl.load(R + rows).to(tl.float32)
        tl.store(Y + rows, (residual + projected).to(tl.bfloat16))

    return _pair_gate14, _pair_down14


def _original(signs):
    return signs.view(torch.uint8).view(-1, 16, 2).transpose(1, 2).contiguous().view(-1)


class Projection:
    """Keep v12 magnitude words, pairing sign bytes at lane t and t+16."""

    def __init__(self, kind, *weights):
        if kind not in ("gate", "down"):
            raise ValueError("requires a Qwen MLP projection")
        self._bind(single11.Projection(kind, *weights))

    # Reuse the checked launch path, while keeping the storage type distinct
    # so v12 GEMM cannot interpret paired signs as the old byte layout.
    _validate = single11.Projection._validate
    _decode = single11.Projection._decode

    def _bind(self, source):
        self.device, self.kind, self.shape = source.device, source.kind, source.shape
        self.lanes, self.side_rows = source.lanes, source.side_rows
        self.grid, self.params, self.options = source.grid, source.params, source.options
        self.cache, self.calls = source.cache, 0
        self._validate()
        args = list(source.args)
        for i in range(2, len(args) - 1, 3):
            old = args[i]
            signs = old.view(-1, 2, 16).transpose(1, 2).contiguous().view(torch.uint16).view(-1)
            if not torch.equal(_original(signs), old.view(-1)):
                raise RuntimeError("sign plane conversion changed weight bits")
            args[i] = signs
        self.args = tuple(args)
        self.packed_bytes = sum(t.nbytes for t in args)
        if self.packed_bytes != source.packed_bytes:
            raise RuntimeError("unexpected change in packed size")
        self.kernel = kernels()[0 if self.kind == "gate" else 1]
        self.run = None

    def materialize(self, slot=0):
        self._validate()
        if not (slot == 0 or (slot == 1 and self.kind == "gate")):
            raise ValueError("bad matrix slot")
        table, p, signs = self.args[3*slot:3*slot+3]
        out = table.new_empty(self.shape)
        single11.kernels()[3][(2 * signs.numel() // 256,)](
            table, p, _original(signs), self.args[-1], out.view(torch.uint16),
            *self.shape, self.lanes, 256, num_warps=4,
        )
        return out


def upgrade(old):
    """Convert checked single11 storage once, without recreating the matrix."""
    if type(old) is not single11.Projection or old.kind not in ("gate", "down"):
        raise ValueError("expected unmodified single11 MLP storage")
    new = Projection.__new__(Projection)
    new._bind(old)
    return new
