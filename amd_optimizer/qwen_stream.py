"""Interleaved BF16 Gate-Up projection snapshot for single-token Qwen2.5-7B.

One 16-byte group holds four consecutive products for each of the two
accumulators of a lane. The activation and prefill weights stay in native
order. The decode snapshot costs an extra 271,581,184 bytes per layer.
"""

from functools import lru_cache

import torch

# Rows, warps, number of sequential steps per lane in one loop body.
_DEFAULT = (1, 1, 4)
_TILES = ((1, 1, 8), _DEFAULT, (1, 1, 16), (2, 2, 8), (4, 4, 8), (4, 2, 8))


@torch.no_grad()
def _pack(gate, up):
    rows = gate.shape[0]
    packed = gate.new_empty((rows, 28, 32, 4, 2))
    for i, w in enumerate((gate, up)):
        # packed[r, b, l, s, i] = w_i[r, (4*b+s)*32+l]
        packed[..., i].copy_(w.view(rows, 28, 4, 32).transpose(-1, -2))
    return packed


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _finish(acc, BM: tl.constexpr):
        for level in tl.static_range(5):
            halves = tl.reshape(acc, BM, 2, 32 >> (level + 1))
            lhs, rhs = tl.split(tl.permute(halves, 0, 2, 1))
            acc = lhs + rhs
        return tl.reshape(acc, BM).to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _unpack(word):
        bits = word.to(tl.uint32)
        return (bits << 16).to(tl.float32, bitcast=True), (bits & 0xffff0000).to(tl.float32, bitcast=True)

    @triton.jit
    def _stream(X, W, Y, BM: tl.constexpr, UNROLL: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        lanes = tl.arange(0, 32)
        offsets = rows[:, None] * 3584 + tl.arange(0, 128)[None, :]
        ga = tl.full((BM, 32), 0.0, tl.float32)
        ua = tl.full((BM, 32), 0.0, tl.float32)
        for base in range(0, 3584, 32 * UNROLL):
            for i in tl.static_range(UNROLL // 4):
                start = base + i * 128
                # Each int32 contains the little-endian gate/up BF16 pair.
                block = tl.load(W + offsets + start)
                even, odd = tl.split(tl.reshape(block, BM, 32, 2, 2))
                v0, v2 = tl.split(even)
                v1, v3 = tl.split(odd)
                g0, u0 = _unpack(v0)
                g1, u1 = _unpack(v1)
                g2, u2 = _unpack(v2)
                g3, u3 = _unpack(v3)
                x0 = tl.load(X + start + lanes).to(tl.float32)
                x1 = tl.load(X + start + lanes + 32).to(tl.float32)
                x2 = tl.load(X + start + lanes + 64).to(tl.float32)
                x3 = tl.load(X + start + lanes + 96).to(tl.float32)
                ga = x0[None, :] * g0.to(tl.float32) + ga
                ua = x0[None, :] * u0.to(tl.float32) + ua
                ga = x1[None, :] * g1.to(tl.float32) + ga
                ua = x1[None, :] * u1.to(tl.float32) + ua
                ga = x2[None, :] * g2.to(tl.float32) + ga
                ua = x2[None, :] * u2.to(tl.float32) + ua
                ga = x3[None, :] * g3.to(tl.float32) + ga
                ua = x3[None, :] * u3.to(tl.float32) + ua
        gate = _finish(ga, BM)
        up = _finish(ua, BM)
        rounded = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16)
        tl.store(Y + rows, rounded.to(tl.float32) * up)

    return _stream


def _config(tile):
    if tile not in _TILES or any(type(v) is not int for v in tile):
        raise ValueError("unknown packed gate-up launch tile")
    bm, warps, unroll = tile
    return dict(BM=bm, UNROLL=unroll), dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)


def _version(tensor):
    return None if tensor.is_inference() else tensor._version


class _Stream:
    def __init__(self, gate_weight, up_weight, tile):
        constants, self._options = _config(tile)
        self._args = tuple(constants.values())
        self._grid = (18944 // constants["BM"], 1, 1)
        weights = gate_weight, up_weight
        if not all(isinstance(w, torch.Tensor) and w.is_cuda for w in weights):
            raise ValueError("expected two GPU projection weights")
        self._device = gate_weight.device
        self._sources = tuple((w, w.data_ptr(), _version(w)) for w in weights)
        self._validate()
        self._packed = _pack(*weights).view(torch.int32)
        self._pointer = self._packed.data_ptr()
        self._run = None
        self.calls = 0

    def _validate(self):
        if torch.cuda.current_device() != self._device.index or any(
            w.device != self._device
            or w.shape != (18944, 3584)
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or w.is_neg()
            or not p
            or w.data_ptr() != p
            or _version(w) != version
            for w, p, version in self._sources
        ):
            raise ValueError("expected unchanged BF16 gate and up matrices on active GPU")

    def _decode(self, x):
        if torch.is_grad_enabled():
            raise RuntimeError("packed gate-up GEMV requires inference mode")
        if (
            x.shape != (1, 3584)
            or x.device != self._device
            or x.dtype != torch.bfloat16
            or x.is_neg()
            or not x.is_contiguous()
            or torch.cuda.current_device() != self._device.index
        ):
            raise ValueError("expected contiguous [1, 3584] BF16 input on active GPU")
        y = x.new_empty((1, 18944))
        xp, yp = x.data_ptr(), y.data_ptr()
        if not xp or not yp:
            raise ValueError("expected nonempty GPU storage")
        aligned = not ((xp | self._pointer | yp) & 15)
        if self._run is None or not aligned:
            import triton

            compiled = _kernel()[self._grid](x, self._packed, y, *self._args, **self._options)
            if triton.__version__.startswith("3.4.") and aligned:
                self._run = compiled[self._grid]
        else:
            self._run(xp, self._pointer, yp, *self._args)
        self.calls += 1
        return y

    def __call__(self, x):
        self._validate()
        return self._decode(x)


def make_stream(gate_weight, up_weight, *, tile=_DEFAULT):
    """Pack frozen weights once, then launch on the same stream for one caller.

    Rebind after any source change. Validation checks pointers, metadata and
    ordinary PyTorch version counters. Inference tensors lack those counters,
    and writes through .data or external aliases may also evade detection.
    The private _decode path assumes _validate was called on request entry.
    """
    return _Stream(gate_weight, up_weight, tile)


def offline_compile(target):
    """Build the selected packed kernel without launching it."""
    import triton
    from triton.compiler import ASTSource

    constants, options = _config(_DEFAULT)
    signature = dict(X="*bf16", W="*i32", Y="*bf16")
    signature.update(dict.fromkeys(constants, "constexpr"))
    source = ASTSource(_kernel(), signature=signature, constexprs=constants)
    return triton.compile(source, target=target, options=options)
