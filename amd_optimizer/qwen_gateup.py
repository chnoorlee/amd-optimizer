"""Single-token BF16 Qwen2.5-7B gate and up GEMVs with a SwiGLU epilogue.

The ordered reduction matches the tested Henry stack. Validate bitwise
equivalence again when changing the accelerator, model or runtime.
"""

from functools import lru_cache

import torch

# Rows per program, warps per program, inner-loop unrolling.
_DEFAULT = (1, 1, 8)
_TUNED = (1, 1, 4)
_TILES = (
    (4, 4, 8),
    (4, 4, 4),
    (2, 2, 4),
    (2, 2, 8),
    (4, 2, 4),
    (8, 4, 4),
    (8, 8, 4),
    (8, 8, 8),
    (1, 1, 8),
    (4, 4, 16),
    (4, 2, 8),
    (8, 4, 8),
    (2, 1, 8),
    (1, 1, 16),
    (1, 1, 4),
    (1, 1, 7),
    (1, 1, 14),
    (1, 1, 28),
    (2, 2, 14),
    (4, 4, 14),
)


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _finish(acc, BM: tl.constexpr):
        # Fix the addition tree independently of the launch configuration.
        for level in tl.static_range(5):
            halves = tl.reshape(acc, BM, 2, 32 >> (level + 1))
            lhs, rhs = tl.split(tl.permute(halves, 0, 2, 1))
            acc = lhs + rhs
        return tl.reshape(acc, BM).to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _gateup(X, G, U, Y, BM: tl.constexpr, UNROLL: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        lanes = tl.arange(0, 32)
        gate_acc = tl.full((BM, 32), 0.0, tl.float32)
        up_acc = tl.full((BM, 32), 0.0, tl.float32)
        for base in range(0, 3584, 32 * UNROLL):
            for i in tl.static_range(UNROLL):
                cols = base + i * 32 + lanes
                x = tl.load(X + cols).to(tl.float32)
                offset = rows[:, None] * 3584 + cols[None, :]
                g = tl.load(G + offset).to(tl.float32)
                u = tl.load(U + offset).to(tl.float32)
                gate_acc = x[None, :] * g + gate_acc
                up_acc = x[None, :] * u + up_acc
        gate = _finish(gate_acc, BM)
        up = _finish(up_acc, BM)
        # Preserve all four BF16 boundaries of the unfused reference.
        rounded = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16)
        tl.store(Y + rows, rounded.to(tl.float32) * up)

    return _gateup


def _config(tile):
    if tile not in _TILES or any(type(v) is not int for v in tile):
        raise ValueError("unknown gate-up launch tile")
    bm, warps, unroll = tile
    return dict(BM=bm, UNROLL=unroll), dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)


def make_gateup(gate_weight, up_weight, *, tile=_DEFAULT):
    """Bind two fixed, bias-free [18944, 3584] matrices to a single-token launcher."""
    constants, options = _config(tile)
    args = tuple(constants.values())
    grid = (18944 // constants["BM"], 1, 1)
    weights = (gate_weight, up_weight)
    if not all(isinstance(w, torch.Tensor) and w.is_cuda for w in weights):
        raise ValueError("expected two GPU projection weights")
    device = gate_weight.device
    pointers = tuple(w.data_ptr() for w in weights)
    aligned_weights = all(p % 16 == 0 for p in pointers)
    run = None

    def validate():
        if torch.cuda.current_device() != device.index or any(
            w.device != device
            or w.shape != (18944, 3584)
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or w.is_neg()
            or not p
            or w.data_ptr() != p
            for w, p in zip(weights, pointers, strict=True)
        ):
            raise ValueError("expected unchanged BF16 gate and up matrices on active GPU")

    def decode(x):
        nonlocal run
        if torch.is_grad_enabled():
            raise RuntimeError("gate-up GEMV requires inference mode")
        if (
            x.shape != (1, 3584)
            or x.device != device
            or x.dtype != torch.bfloat16
            or x.is_neg()
            or not x.is_contiguous()
            or torch.cuda.current_device() != device.index
        ):
            raise ValueError("expected contiguous [1, 3584] BF16 input on active GPU")
        y = x.new_empty((1, 18944))
        xp, yp = x.data_ptr(), y.data_ptr()
        if not xp or not yp:
            raise ValueError("expected nonempty GPU storage")
        aligned = aligned_weights and not ((xp | yp) & 15)
        if run is None or not aligned:
            import triton

            compiled = _kernel()[grid](x, *weights, y, *args, **options)
            if triton.__version__.startswith("3.4.") and aligned:
                run = compiled[grid]
        else:
            run(xp, *pointers, yp, *args)
        forward.calls += 1
        return y

    def forward(x):
        validate()
        return decode(x)

    validate()
    forward.calls = 0
    forward._validate = validate
    forward._decode = decode
    return forward


def offline_compile(target, *, tuned=False):
    """Build the selected gate-up tile without launching it."""
    import triton
    from triton.compiler import ASTSource

    constants, options = _config(_TUNED if tuned else _DEFAULT)
    signature = dict.fromkeys(("X", "G", "U", "Y"), "*bf16")
    signature.update(dict.fromkeys(constants, "constexpr"))
    source = ASTSource(_kernel(), signature=signature, constexprs=constants)
    return triton.compile(source, target=target, options=options)
