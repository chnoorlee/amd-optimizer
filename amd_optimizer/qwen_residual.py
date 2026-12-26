"""Decode O or Down GEMV with a BF16 residual addition for Qwen2.5-7B.

The reduction order follows qwen_gemv on Henry. Confirm exact equivalence
on the intended accelerator and runtime before enabling this candidate.
"""

from functools import lru_cache

import torch

# (rows, warps, unroll), with no split-K or partial global sums.
_TILES = (
    (1, 1, 8), (1, 1, 16), (2, 2, 8), (2, 2, 16),
    (4, 4, 8), (4, 4, 16), (8, 4, 8), (8, 1, 8),
    (8, 4, 16), (2, 1, 8), (4, 2, 8), (4, 2, 16),
)
_DEFAULTS = {18944: (1, 1, 16), 3584: (4, 2, 8)}


def _config(k, tile=None):
    if type(k) is not int or k not in (3584, 18944):
        raise ValueError("expected a Qwen2.5-7B O or Down projection")
    tile = _DEFAULTS[k] if tile is None else tile
    if tile not in _TILES or any(type(v) is not int for v in tile):
        raise ValueError("unknown projection tile")
    rows, warps, unroll = tile
    s = 32 if k == 18944 else 16
    return dict(K=k, S=s, BM=rows, UNROLL=unroll), dict(num_warps=warps, num_stages=1)


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _project(X, W, R, Y, K: tl.constexpr, S: tl.constexpr, BM: tl.constexpr, UNROLL: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        lanes = tl.arange(0, S)
        acc = tl.full((BM, S), 0.0, tl.float32)
        for base in range(0, K, S * UNROLL):
            for i in tl.static_range(UNROLL):
                cols = base + i * S + lanes
                x = tl.load(X + cols).to(tl.float32)
                w = tl.load(W + rows[:, None] * K + cols[None, :]).to(tl.float32)
                acc = x[None, :] * w + acc
        # A layout-dependent sum can change which side of a BF16 tie is selected.
        for level in tl.static_range(4 if S == 16 else 5):
            halves = tl.reshape(acc, BM, 2, S >> (level + 1))
            lhs, rhs = tl.split(tl.permute(halves, 0, 2, 1))
            acc = lhs + rhs
        # F.linear returns BF16 before the residual is added.
        projected = tl.reshape(acc, BM).to(tl.bfloat16)
        residual = tl.load(R + rows).to(tl.float32)
        tl.store(Y + rows, (residual + projected.to(tl.float32)).to(tl.bfloat16))

    return _project


def make_projection(weight, *, tile=None):
    """Bind a fixed [3584, K] weight. Return residual + linear(x, weight)."""
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.ndim != 2
        or weight.shape[0] != 3584
        or not weight.is_contiguous()
    ):
        raise ValueError("expected contiguous [3584, K] GPU matrix")
    k = weight.shape[1]
    constants, options = _config(k, tile)
    args = tuple(constants.values())
    grid = (3584 // constants["BM"], 1, 1)
    device, storage = weight.device, weight.data_ptr()
    run = None

    def validate():
        if (
            weight.shape != (3584, k)
            or weight.device != device
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or weight.is_neg()
            or not storage
            or weight.data_ptr() != storage
            or torch.cuda.current_device() != device.index
        ):
            raise ValueError("expected unchanged contiguous BF16 weight on active GPU")

    def decode(x, residual):
        nonlocal run
        if torch.is_grad_enabled():
            raise RuntimeError("residual GEMV requires inference mode")
        if (
            torch.cuda.current_device() != device.index
            or x.shape != (1, k)
            or residual.shape != (1, 1, 3584)
            or x.device != device
            or residual.device != device
            or x.dtype != torch.bfloat16
            or residual.dtype != torch.bfloat16
            or not x.is_contiguous()
            or not residual.is_contiguous()
            or x.is_neg()
            or residual.is_neg()
        ):
            raise ValueError("expected contiguous BF16 [1, K] and [1, 1, 3584] on active GPU")
        y = residual.new_empty((1, 1, 3584))
        xp, rp, yp = x.data_ptr(), residual.data_ptr(), y.data_ptr()
        if not xp or not rp or not yp:
            raise ValueError("expected nonempty GPU storage")
        aligned = not ((xp | storage | rp | yp) & 15)
        if run is None or not aligned:
            import triton

            compiled = _kernel()[grid](x, weight, residual, y, *args, **options)
            if triton.__version__.startswith("3.4.") and aligned:
                run = compiled[grid]
        else:
            run(xp, storage, rp, yp, *args)
        forward.calls += 1
        return y

    def forward(x, residual):
        validate()
        return decode(x, residual)

    validate()
    forward.calls = 0
    forward._validate = validate
    forward._decode = decode
    return forward


def offline_compile(target, k):
    """Compile one of the two fixed projections without invoking the GPU."""
    constants, options = _config(k)
    import triton
    from triton.compiler import ASTSource

    signature = dict.fromkeys(("X", "W", "R", "Y"), "*bf16")
    signature.update(dict.fromkeys(constants, "constexpr"))
    source = ASTSource(_kernel(), signature=signature, constexprs=constants)
    return triton.compile(source, target=target, options=options)
