"""Decode QKV GEMV with separate native-order BF16 projection weights.

The FP32 reduction order was measured on Henry. Check bitwise equivalence
before using this candidate on a different model, runtime or accelerator.
"""

from functools import lru_cache

import torch

_OPTIONS = dict(num_warps=2, num_stages=1)
_GRID = (576, 1, 1)
_SHAPES = ((3584, 3584), (512, 3584), (512, 3584), (3584,), (512,), (512,))


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _project(X, W, B, rows, S: tl.constexpr):
        lanes = tl.arange(0, S)
        acc = tl.full((8, S), 0.0, tl.float32)
        for base in range(0, 3584, S * 8):
            for i in tl.static_range(8):
                cols = base + i * S + lanes
                x = tl.load(X + cols).to(tl.float32)
                w = tl.load(W + rows[:, None] * 3584 + cols[None, :]).to(tl.float32)
                acc = x[None, :] * w + acc
        for level in tl.static_range(4 if S == 16 else 5):
            halves = tl.reshape(acc, 8, 2, S >> (level + 1))
            lhs, rhs = tl.split(tl.permute(halves, 0, 2, 1))
            acc = lhs + rhs
        # The epilogue bias precedes the only conversion to BF16.
        return tl.reshape(acc, 8) + tl.load(B + rows).to(tl.float32)

    @triton.jit
    def _qkv(X, Q, K, V, QB, KB, VB, Y):
        pid = tl.program_id(0)
        out = pid * 8 + tl.arange(0, 8)
        if pid < 448:
            result = _project(X, Q, QB, out, 16)
        else:
            weight = tl.where(pid < 512, K, V)
            bias = tl.where(pid < 512, KB, VB)
            result = _project(X, weight, bias, out % 512, 32)
        tl.store(Y + out, result)

    return _qkv


def make_qkv(qw, kw, vw, qb, kb, vb):
    """Bind unchanged Qwen2.5-7B matrices and return three views in Q, K, V order."""
    weights = (qw, kw, vw, qb, kb, vb)
    if not all(isinstance(t, torch.Tensor) for t in weights):
        raise ValueError("expected all Q, K, V weights and biases")
    device = qw.device
    if device.type != "cuda":
        raise ValueError("expected Qwen2.5-7B GPU projections")
    pointers = tuple(t.data_ptr() for t in weights)
    aligned_weights = all(p % 16 == 0 for p in pointers)
    run = None

    def validate():
        if torch.cuda.current_device() != device.index or any(
            t.shape != shape
            or t.device != device
            or t.dtype != torch.bfloat16
            or not t.is_contiguous()
            or t.is_neg()
            or not p
            or t.data_ptr() != p
            for t, shape, p in zip(weights, _SHAPES, pointers, strict=True)
        ):
            raise ValueError("expected unchanged BF16 Qwen2.5-7B projections on active GPU")

    def decode(x):
        nonlocal run
        if torch.is_grad_enabled():
            raise RuntimeError("QKV GEMV requires inference mode")
        if (
            x.shape != (1, 3584)
            or x.device != device
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.is_neg()
            or torch.cuda.current_device() != device.index
        ):
            raise ValueError("expected [1, 3584] contiguous BF16 on active GPU")
        out = x.new_empty((1, 4608))
        xp, yp = x.data_ptr(), out.data_ptr()
        if not xp or not yp:
            raise ValueError("expected nonempty GPU storage")
        aligned = aligned_weights and not ((xp | yp) & 15)
        if run is None or not aligned:
            import triton

            compiled = _kernel()[_GRID](x, *weights, out, **_OPTIONS)
            if triton.__version__.startswith("3.4.") and aligned:
                run = compiled[_GRID]
        else:
            run(xp, *pointers, yp)
        forward.calls += 1
        return out.split((3584, 512, 512), dim=1)

    def forward(x):
        validate()
        return decode(x)

    validate()
    forward.calls = 0
    forward._validate = validate
    forward._decode = decode
    return forward


def offline_compile(target):
    """Compile the fixed BF16 candidate without executing the kernel."""
    import triton
    from triton.compiler import ASTSource

    signature = dict.fromkeys(("X", "Q", "K", "V", "QB", "KB", "VB", "Y"), "*bf16")
    source = ASTSource(_kernel(), signature=signature, constexprs={})
    return triton.compile(source, target=target, options=_OPTIONS)
