"""Ordered, bias-free BF16 Decode GEMV candidates for Qwen2.5-7B.

The FP32 reduction schedule is empirical for the tested CUDA stack. Verify
bitwise equality on each target before enabling any of these candidates.
"""

from functools import lru_cache

import torch

# (out, in) -> (lanes per row, rows per program, warps per program)
_TILES = {
    (18944, 3584): (32, 4, 4),
    (3584, 18944): (32, 8, 4),
    (3584, 3584): (16, 8, 1),
    (512, 3584): (32, 4, 4),
}


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _gemv(X, W, Y, K: tl.constexpr, S: tl.constexpr, BM: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        lanes = tl.arange(0, S)
        acc = tl.full((BM, S), 0.0, tl.float32)
        # Keep one sequential FP32 sum per residue class modulo S.
        for base in range(0, K, S * 8):
            for i in tl.static_range(8):
                cols = base + i * S + lanes
                x = tl.load(X + cols).to(tl.float32)
                w = tl.load(W + rows[:, None] * K + cols[None, :]).to(tl.float32)
                acc = x[None, :] * w + acc
        # A plain tl.sum permits layout-dependent reordering of the additions.
        for level in tl.static_range(4 if S == 16 else 5):
            halves = tl.reshape(acc, BM, 2, S >> (level + 1))
            lhs, rhs = tl.split(tl.permute(halves, 0, 2, 1))
            acc = lhs + rhs
        tl.store(Y + rows, tl.reshape(acc, BM))

    return _gemv


def _config(n, k):
    if type(n) is not int or type(k) is not int or (n, k) not in _TILES:
        raise ValueError("expected a Qwen2.5-7B projection shape")
    s, bm, warps = _TILES[n, k]
    return dict(K=k, S=s, BM=bm), dict(num_warps=warps, num_stages=1)


def make_gemv(weight):
    """Bind one contiguous BF16 matrix [N, K] for single-token inputs [1, K]."""
    if weight.ndim != 2 or not weight.is_cuda or weight.dtype != torch.bfloat16:
        raise ValueError("expected BF16 GPU matrix")
    n, k = weight.shape
    constants, options = _config(n, k)
    device, storage = weight.device, weight.data_ptr()
    grid = (n // constants["BM"], 1, 1)
    args = tuple(constants.values())
    run = None

    def validate():
        if (
            weight.shape != (n, k)
            or weight.dtype != torch.bfloat16
            or weight.device != device
            or weight.data_ptr() != storage
            or not weight.is_contiguous()
            or weight.is_neg()
            or torch.cuda.current_device() != device.index
        ):
            raise ValueError("expected unchanged contiguous weight on active GPU")

    def decode(x):
        nonlocal run
        if torch.is_grad_enabled():
            raise RuntimeError("GEMV requires inference mode")
        if (
            x.shape != (1, k)
            or x.dtype != torch.bfloat16
            or x.device != device
            or x.is_neg()
            or not x.is_contiguous()
            or torch.cuda.current_device() != device.index
        ):
            raise ValueError("expected contiguous [1, K] BF16 input on active GPU")
        y = x.new_empty((1, n))
        aligned = not ((x.data_ptr() | storage | y.data_ptr()) & 15)
        if run is None or not aligned:
            import triton

            compiled = _kernel()[grid](x, weight, y, *args, **options)
            if triton.__version__.startswith("3.4.") and aligned:
                run = compiled[grid]
        else:
            run(x, weight, y, *args)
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


def offline_compile(target, n, k):
    """Compile the selected tile without executing the candidate."""
    constants, options = _config(n, k)
    import triton
    from triton.compiler import ASTSource

    signature = dict(X="*bf16", W="*bf16", Y="*bf16")
    signature.update(dict.fromkeys(constants, "constexpr"))
    source = ASTSource(_kernel(), signature=signature, constexprs=constants)
    return triton.compile(source, target=target, options=options)
