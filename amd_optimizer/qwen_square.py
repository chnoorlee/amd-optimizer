"""Fuse a Qwen2.5-7B residual addition and the FP32 squares used by native mean."""

from functools import lru_cache

import torch

_OPTIONS = dict(num_warps=2, num_stages=1, enable_fp_fusion=False)


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _add_square(X, R, OUT, SQUARES):
        # Every 3584-wide row consists of seven complete tiles.
        i = tl.program_id(0) * 512 + tl.arange(0, 512)
        x = tl.load(X + i).to(tl.float32)
        r = tl.load(R + i).to(tl.float32)
        rounded = (x + r).to(tl.bfloat16)
        tl.store(OUT + i, rounded)
        y = rounded.to(tl.float32)
        tl.store(SQUARES + i, y * y)

    return _add_square


def make_add_square():
    """Return a single-caller launcher for contiguous BF16 [1, tokens, 3584]."""
    runners = {}

    def add_square(x, residual):
        if torch.is_grad_enabled():
            raise RuntimeError("residual addition requires inference mode")
        if (
            x.ndim != 3
            or x.shape[0] != 1
            or x.shape[2] != 3584
            or not 0 < x.numel() < 2**31
            or residual.shape != x.shape
            or x.dtype != torch.bfloat16
            or residual.dtype != torch.bfloat16
            or not x.is_contiguous()
            or not residual.is_contiguous()
            or x.is_neg()
            or residual.is_neg()
            or not x.is_cuda
            or residual.device != x.device
            or torch.cuda.current_device() != x.device.index
        ):
            raise ValueError("expected contiguous BF16 [1, tokens, 3584] on the active GPU")

        out = torch.empty_like(x)
        squares = torch.empty_like(x, dtype=torch.float32)
        args = (x, residual, out, squares)
        key = (x.device, x.shape[1])
        # A contiguous view may start at an offset that breaks JIT alignment.
        aligned = not (
            (x.data_ptr() | residual.data_ptr() | out.data_ptr() | squares.data_ptr()) & 15
        )
        run = runners.get(key) if aligned else None
        if run is None:
            import triton

            grid = (x.numel() // 512, 1, 1)
            compiled = _kernel()[grid](*args, **_OPTIONS)
            if triton.__version__.startswith("3.4.") and aligned and len(runners) < 16:
                runners[key] = compiled[grid]
        else:
            run(*args)
        add_square.calls += 1
        return out, squares

    add_square.calls = 0
    return add_square


def offline_compile(target):
    """Generate a Triton binary for the fixed BF16 kernel without executing it."""
    import triton
    from triton.compiler import ASTSource

    signature = dict(X="*bf16", R="*bf16", OUT="*bf16", SQUARES="*fp32")
    source = ASTSource(_kernel(), signature=signature, constexprs={})
    return triton.compile(source, target=target, options=_OPTIONS)
