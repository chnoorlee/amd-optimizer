"""Losslessly pack frozen BF16 Qwen2.5-7B decode MLP and O weights.

Each group of eight stores three uint32 words plus a sign byte. Any row
whose weights need the omitted exponent bits marks its entire launch tile
for the original BF16 path. Both paths preserve the lane reduction tree.
"""
from functools import lru_cache

import torch

from . import qwen_gateup, qwen_residual

GATE_TILE = (1, 1, 8)
DOWN_TILE = (1, 1, 16)
O_TILE = (4, 2, 8)


@lru_cache(maxsize=1)
def _kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _pack13(W, Packed, Signs, Invalid, N: tl.constexpr, K: tl.constexpr, S: tl.constexpr):
        p = tl.program_id(0)
        lane = tl.arange(0, 512)
        linear = p * 512 + lane
        # Plane-major, the same consecutive lanes are used by all output rows.
        row = (linear // S) % N
        col = (linear // (N * S)) * (8 * S) + linear % S
        off = row * K + col
        invalid = tl.full((512,), 0, tl.int32)
        sign = tl.full((512,), 0, tl.int32)
        low = tl.full((512,), 0, tl.uint32)
        mid = tl.full((512,), 0, tl.uint32)
        high = tl.full((512,), 0, tl.uint32)
        for i in tl.static_range(8):
            w = tl.load(W + off + i * S).to(tl.uint16, bitcast=True).to(tl.uint32)
            invalid = invalid | ((w & 0x7000) ^ 0x3000).to(tl.int32)
            sign = sign | ((w >> 15) << i).to(tl.int32)
            bits = w & 4095
            if i < 3:
                low = low | (bits << (i*12))
            if i == 2:
                mid = mid | (bits >> 8)
            if i >= 3 and i < 6:
                mid = mid | (bits << (i*12-32))
            if i == 5:
                high = high | (bits >> 4)
            if i >= 6:
                high = high | (bits << (i*12-64))
        tl.store(Packed + linear, low)
        tl.store(Packed + linear + N * (K // 8), mid)
        tl.store(Packed + linear + N * (K // 4), high)
        tl.store(Signs + linear, sign)
        tl.atomic_or(Invalid + row, 1, mask=invalid != 0, sem='relaxed')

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
        if tl.max(tl.load(Bad + rows), axis=0) != 0:
            for start in range(0, K, 8 * S):
                for i in tl.static_range(8):
                    col = start + i * S + lanes
                    x = tl.load(X + col).to(tl.float32)
                    off = rows[:, None] * K + col[None, :]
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
    def _packed_gateup(X, G, P, Signs, Up, UP, USigns, Bad, Y, BM: tl.constexpr, U: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        g, u = _accum(X, G, P, Signs, Up, UP, USigns, Bad, rows, 18944, 3584, 32, BM, U, True)
        gate = _finish(g, BM, 32)
        up = _finish(u, BM, 32)
        rounded = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16)
        tl.store(Y + rows, rounded.to(tl.float32) * up)

    @triton.jit
    def _packed_project(X, W, P, Signs, Bad, R, Y,
                        K: tl.constexpr, S: tl.constexpr, BM: tl.constexpr, U: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        acc, _ = _accum(X, W, P, Signs, W, P, Signs, Bad, rows, 3584, K, S, BM, U, False)
        projected = _finish(acc, BM, S)
        residual = tl.load(R + rows).to(tl.float32)
        tl.store(Y + rows, (residual + projected).to(tl.bfloat16))

    return _pack13, _packed_gateup, _packed_project


def _check_tile(tile, k, lanes):
    if (not isinstance(tile, tuple) or len(tile) != 3
            or any(type(v) is not int for v in tile)
            or tile[0] not in (1, 2, 4, 8) or tile[1] not in (1, 2, 4, 8)
            or tile[2] not in (8, 16, 32) or k % (lanes * tile[2])):
        raise ValueError("invalid packed (rows, warps, unroll) tile")
    return tile


def _pack(weights, lanes):
    rows, k = weights[0].shape
    n = rows * k // 8
    bad = weights[0].new_zeros((rows,), dtype=torch.int32)
    args = []
    size = bad.nbytes
    for w in weights:
        packed = w.new_empty((3, n), dtype=torch.uint32)
        signs = w.new_empty((n,), dtype=torch.uint8)
        _kernels()[0][(n // 512,)](w, packed, signs, bad, rows, k, lanes)
        args.extend((w, packed, signs))
        size += packed.nbytes + signs.nbytes
    return (*args, bad), size


class _Binding:
    def __init__(self, native, weights, lanes, tile, *, buffers=None, versions=None):
        import triton

        self._native = native
        self._weights = weights
        self._lanes = lanes
        self._device = weights[0].device
        self._pair = len(weights) == 2
        rows, self._k = weights[0].shape
        bm, warps, unroll = _check_tile(tile, self._k, lanes)
        self._versions = versions or tuple(None if w.is_inference() else w._version for w in weights)
        self._buffers = buffers or _pack(weights, lanes)
        self._args, self.packed_bytes = self._buffers
        self.fallback_rows = self._args[-1]
        self._grid = (rows // bm, 1, 1)
        self._params = (bm, unroll // 8) if self._pair else (self._k, lanes, bm, unroll // 8)
        self._options = dict(num_warps=warps, num_stages=1)
        if self._pair:
            self._options["enable_fp_fusion"] = False
        self._kernel = _kernels()[1 if self._pair else 2]
        self._cacheable = (triton.__version__.startswith("3.4.")
                           and all(t.data_ptr() % 16 == 0 for t in self._args))
        self._run = None
        self.calls = 0

    def _validate(self):
        self._native._validate()
        if any(v is not None and w._version != v for w, v in zip(self._weights, self._versions, strict=True)):
            raise ValueError("weights changed since packing")

    def with_tile(self, tile):
        """Share packed storage with a new launch configuration and independent counter."""
        self._validate()
        return _Binding(self._native, self._weights, self._lanes, tile,
                        buffers=self._buffers, versions=self._versions)

    def _decode(self, x, *residual):
        if torch.is_grad_enabled():
            raise RuntimeError("packed decode requires inference mode")
        inputs = (x, *residual)
        shapes = ((1, self._k),) if self._pair else ((1, self._k), (1, 1, 3584))
        if (len(inputs) != len(shapes) or torch.cuda.current_device() != self._device.index
                or any(not isinstance(t, torch.Tensor) or t.shape != shape or t.device != self._device
                       or t.dtype != torch.bfloat16 or t.is_neg() or not t.is_contiguous() or not t.data_ptr()
                       for t, shape in zip(inputs, shapes, strict=True))):
            raise ValueError("expected a single contiguous BF16 token on the active GPU")
        y = x.new_empty((1, 18944) if self._pair else (1, 1, 3584))
        args = (x, *self._args, *residual, y, *self._params)
        aligned = self._cacheable and all(t.data_ptr() % 16 == 0 for t in inputs)
        if self._run is None or not aligned:
            compiled = self._kernel[self._grid](*args, **self._options)
            if aligned:
                self._run = compiled[self._grid]
        else:
            self._run(*args)
        self.calls += 1
        return y

    def __call__(self, *inputs):
        self._validate()
        return self._decode(*inputs)


def make_gateup(gate_weight, up_weight, *, tile=GATE_TILE):
    """Bind immutable gate and up weights. Both use the union of flagged rows."""
    native = qwen_gateup.make_gateup(gate_weight, up_weight)
    return _Binding(native, (gate_weight, up_weight), 32, tile)


def make_projection(weight, *, tile=None):
    """Bind a frozen O or Down projection with a BF16 residual."""
    native = qwen_residual.make_projection(weight)
    down = weight.shape[1] == 18944
    if tile is None:
        tile = DOWN_TILE if down else O_TILE
    return _Binding(native, (weight,), 32 if down else 16, tile)
