"""Lossless, single-copy BF16 storage for frozen Qwen2.5-7B inference.

Only exceptional launch tiles need original BF16 rows. Decode reads from
the two storage regions directly. Prefill materializes one layer at a time.
"""
from functools import lru_cache

import torch

from .packed_mlp import _pack


@lru_cache(maxsize=1)
def kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _read(Packed, Signs, off, stride: tl.constexpr):
        return (tl.load(Packed + off), tl.load(Packed + off + stride),
                tl.load(Packed + off + 2 * stride), tl.load(Signs + off).to(tl.uint32))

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
    def _sparse_gate(X, G, P, Signs, Up, UP, USigns, Bad, Y, BM: tl.constexpr, U: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        g, u = _accum(X, G, P, Signs, Up, UP, USigns, Bad, rows, 18944, 3584, 32, BM, U, True)
        gate = _finish(g, BM, 32)
        up = _finish(u, BM, 32)
        rounded = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16)
        tl.store(Y + rows, rounded.to(tl.float32) * up)

    @triton.jit
    def _sparse_down(X, W, P, Signs, Bad, R, Y,
                        K: tl.constexpr, S: tl.constexpr, BM: tl.constexpr, U: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        acc, _ = _accum(X, W, P, Signs, W, P, Signs, Bad, rows, 3584, K, S, BM, U, False)
        projected = _finish(acc, BM, S)
        residual = tl.load(R + rows).to(tl.float32)
        tl.store(Y + rows, (residual + projected).to(tl.bfloat16))


    @triton.jit
    def _sparse_head(X, W, P, Signs, Bad, Seen, Y, Partial, N: tl.constexpr,
                     B: tl.constexpr, U: tl.constexpr, EOS0: tl.constexpr, EOS1: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * B + tl.arange(0, B)
        acc, _ = _accum(X, W, P, Signs, W, P, Signs, Bad, rows, N, 3584, 16, B, U, False)
        logits = _finish(acc, B, 16).to(tl.bfloat16)
        tl.store(Y + rows, logits)
        banned = (tl.load(Seen + rows) != 0) | (rows == EOS0) | (rows == EOS1)
        score = tl.where(banned, -float("inf"), logits.to(tl.float32))
        bits = score.to(tl.int32, bitcast=True)
        mag = bits & 0x7FFFFFFF
        order = tl.where(mag > 0x7F800000, 0x7FFF0000, tl.where(bits < 0, -mag, mag))
        tl.store(Partial + pid, tl.max(order | (B-1-tl.arange(0, B)), axis=0))


    @triton.jit
    def _materialize(W, P, Signs, Bad, Out, N: tl.constexpr, K: tl.constexpr,
                     S: tl.constexpr, T: tl.constexpr):
        # Consecutive groups of S lanes cover the same K-stripe, as in _pack13.
        idx = tl.program_id(0) * T + tl.arange(0, T)
        row = idx // S % N
        col = idx // (N * S) * (8 * S) + idx % S
        side = tl.load(Bad + row)
        words = _read(P, Signs, idx, N * (K // 8))
        for i in tl.static_range(8):
            val = (_unpack(words, i).to(tl.uint32, bitcast=True) >> 16).to(tl.uint16)
            raw = tl.load(W + (side - 1) * K + col + i * S, mask=side > 0, other=0)
            tl.store(Out + row * K + col + i * S,
                     tl.where(side > 0, raw.to(tl.uint16, bitcast=True), val))

    return _sparse_gate, _sparse_down, _sparse_head, _materialize


# (shape, matrices, lanes, rows per CTA, warps, unroll)
_LAYOUT = {
    "gate": ((18944, 3584), 2, 32, 1, 1, 2),
    "down": ((3584, 18944), 1, 32, 2, 2, 2),
    "head": ((152064, 3584), 1, 16, 8, 4, 1),
}


def _capture(weights, lanes, tile):
    """Compress exceptional blocks to a one-based row index, zero for normal rows."""
    args, _ = _pack(weights, lanes)
    flags = args[-1]
    selected = flags.view(-1, tile).any(dim=1).repeat_interleave(tile)
    rows = selected.nonzero().flatten()
    side = torch.zeros_like(flags)
    side[rows] = torch.arange(1, rows.numel() + 1, device=side.device, dtype=side.dtype)
    new = []
    for w, p, signs in zip(args[0:-1:3], args[1:-1:3], args[2:-1:3], strict=True):
        # Ensure a valid device pointer even for a completely regular layer.
        table = w.index_select(0, rows) if rows.numel() else w.new_empty((1,))
        new.extend((table, p, signs))
    return (*new, side), rows.numel()


class Projection:
    """Private fixed-shape binding. No tensor shares storage with the source matrix."""

    def __init__(self, kind, *weights):
        import triton

        shape, num, self.lanes, bm, warps, u = _LAYOUT[kind]
        if (torch.is_grad_enabled() or len(weights) != num or any(
            w.shape != shape or w.dtype != torch.bfloat16 or not w.is_cuda
            or w.device.index != torch.cuda.current_device() or not w.is_contiguous()
            or not w.data_ptr() or w.is_neg() for w in weights
        )):
            raise ValueError("expected frozen contiguous BF16 weights on the active GPU")
        self.kind = kind
        self.device = weights[0].device
        self.shape = shape
        self.args, self.side_rows = _capture(weights, self.lanes, bm)
        self.packed_bytes = sum(t.nbytes for t in self.args)
        self.grid = (shape[0] // bm, 1, 1)
        self.options = dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)
        self.params = dict(gate=(bm, u), down=(shape[1], self.lanes, bm, u),
                           head=(shape[0], bm, u, 151645, 151643))[kind]
        self.kernel = kernels()[dict(gate=0, down=1, head=2)[kind]]
        self.run = None
        self.cache = triton.__version__.startswith("3.4.")
        self.calls = 0

    def _validate(self):
        if torch.is_grad_enabled() or torch.cuda.current_device() != self.device.index:
            raise RuntimeError("requires inference on the owning device")

    def materialize(self, slot=0):
        self._validate()
        if not (slot == 0 or (slot == 1 and self.kind == "gate")):
            raise ValueError("bad matrix slot")
        table, p, signs = self.args[3*slot:3*slot+3]
        out = table.new_empty(self.shape)
        kernels()[3][(signs.numel() // 256,)](
            table, p, signs, self.args[-1], out.view(torch.uint16),
            *self.shape, self.lanes, 256, num_warps=4,
        )
        return out

    def _decode(self, x, *extra):
        self._validate()
        head = self.kind == "head"
        shapes = ((1, 1, 3584), (1, 152064)) if head else (
            ((1, 3584),) if self.kind == "gate" else ((1, 18944), (1, 1, 3584))
        )
        inputs = (x, *extra)
        if len(inputs) != len(shapes) or any(
            t.shape != shape or t.device != self.device or not t.is_contiguous()
            or t.is_neg() or not t.data_ptr()
            or t.dtype != (torch.bool if head and i else torch.bfloat16)
            for i, (t, shape) in enumerate(zip(inputs, shapes, strict=True))
        ):
            raise ValueError("invalid token, history or residual")
        if head:
            y = x.new_empty((1, 1, 152064))
            partial = x.new_empty((self.grid[0],), dtype=torch.int32)
            result = (y, partial)
            args = (x, *self.args, *extra, y, partial, *self.params)
        else:
            result = x.new_empty((1, 18944) if self.kind == "gate" else (1, 1, 3584))
            args = (x, *self.args, *extra, result, *self.params)
        aligned = self.cache and all(t.data_ptr() % 16 == 0 for t in inputs)
        if self.run is None or not aligned:
            compiled = self.kernel[self.grid](*args, **self.options)
            if aligned:
                self.run = compiled[self.grid]
        else:
            self.run(*args)
        self.calls += 1
        return result
