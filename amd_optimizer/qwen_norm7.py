"""Fused BF16 decode RMSNorm for Qwen2.5-7B on a verified reduction order."""

from functools import lru_cache

import torch

from .qwen_norm import make_norm

_GRID = (1, 1, 1)
_OPTIONS = dict(num_warps=8, num_stages=1, enable_fp_fusion=False)


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _norm7(X, W, Y, eps):
        i = tl.arange(0, 4096)
        x = tl.load(X + i, mask=i < 3584, other=0.0).to(tl.float32)
        w = tl.load(W + i, mask=i < 3584, other=0.0)

        # Match the aligned, single-row ATen FP32 mean on Henry. The 512
        # logical threads each accumulate vectors of four, 2048 entries apart.
        groups = tl.reshape(x * x, 2, 512, 4)
        pairs = tl.sum(groups, axis=0)
        evens, odds = tl.split(tl.reshape(pairs, 512, 2, 2))
        a, c = tl.split(evens)
        b, d = tl.split(odds)
        sums = a + b + c + d
        # The inter-warp tree halves the active width, then the last warp
        # combines adjacent pairs first. Wider reductions could reorder them.
        for level in tl.static_range(4):
            sums = tl.sum(tl.reshape(sums, 2, 256 >> level), axis=0)
        for level in tl.static_range(5):
            sums = tl.sum(tl.reshape(sums, 16 >> level, 2), axis=1)
        variance = tl.reshape(sums, ()) * (1.0 / 3584)
        unit = (x * tl.rsqrt(variance + eps)).to(tl.bfloat16)
        tl.store(Y + i, unit.to(tl.float32) * w.to(tl.float32), mask=i < 3584)

    return _norm7


def make_norm7(module):
    """Use the checked decode reduction only on single-token, batch-one inputs.

    The prefill uses the library mean. Recheck bitwise equality on any other
    runtime or accelerator before selecting this specialized decode variant.
    """
    weight = module.weight
    if weight.shape != (3584,) or weight.dtype != torch.bfloat16:
        raise ValueError("expected BF16 Qwen2.5-7B norm weight of width 3584")
    prefill = make_norm(module, native_mean=True)
    device, storage = weight.device, weight.data_ptr()
    eps = float(module.variance_epsilon)
    run = None

    def decode(x):
        nonlocal run
        if torch.is_grad_enabled() or module.training:
            raise RuntimeError("norm7 requires eval and inference mode")
        if (
            x.shape != (1, 1, 3584)
            or x.dtype != torch.bfloat16
            or x.device != device
            or not x.is_contiguous()
            or x.is_neg()
            or torch.cuda.current_device() != device.index
        ):
            raise ValueError("expected a contiguous BF16 decode row on active GPU")
        out = torch.empty_like(x)
        xp, yp = x.data_ptr(), out.data_ptr()
        aligned = not ((xp | yp | storage) & 15)
        if run is None or not aligned:
            import triton

            compiled = _kernel()[_GRID](x, weight, out, eps, **_OPTIONS)
            if aligned and triton.__version__.startswith("3.4."):
                run = compiled[_GRID]
        else:
            run(xp, storage, yp, eps)
        forward.calls += 1
        forward.norm7_calls += 1
        return out

    def forward(hidden_states):
        if hidden_states.shape == (1, 1, 3584):
            prefill._validate()
            return decode(hidden_states)
        out = prefill(hidden_states)
        forward.calls += 1
        return out

    forward.calls = 0
    forward.norm7_calls = 0
    forward._validate = prefill._validate
    forward._decode = decode
    return forward


def offline_compile(target):
    import triton
    from triton.compiler import ASTSource

    signature = dict(X="*bf16", W="*bf16", Y="*bf16", eps="fp32")
    source = ASTSource(_kernel(), signature=signature, constexprs={})
    return triton.compile(source, target=target, options=_OPTIONS)
