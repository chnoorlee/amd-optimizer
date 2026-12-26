"""BF16 Qwen2.5-7B SiLU and gate multiplication in one Triton launch."""

from functools import lru_cache

import torch

_OPTIONS = dict(num_warps=2, num_stages=1, enable_fp_fusion=False)


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _swiglu(GATE, UP, OUT):
        # A Qwen2.5-7B intermediate row has 74 complete 256-element tiles.
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        gate = tl.load(GATE + i).to(tl.float32)
        up = tl.load(UP + i).to(tl.float32)
        # Match the BF16 output of PyTorch SiLU before the second operation.
        rounded = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16)
        result = rounded.to(tl.float32) * up
        if OUT is None:
            tl.store(GATE + i, result)
        else:
            tl.store(OUT + i, result)

    return _swiglu


def make_swiglu():
    """Bind a single-caller launcher for [1, 18944] or [1, tokens, 18944]."""
    runners = {}

    def swiglu(gate, up):
        if torch.is_grad_enabled():
            raise RuntimeError("SwiGLU requires inference mode")
        if (
            gate.ndim not in (2, 3)
            or gate.shape[0] != 1
            or gate.shape[-1] != 18944
            or not 0 < gate.numel() < 2**31
            or gate.shape != up.shape
            or gate.dtype != torch.bfloat16
            or up.dtype != torch.bfloat16
            or not gate.is_contiguous()
            or not up.is_contiguous()
            or gate.is_neg()
            or up.is_neg()
            or not gate.is_cuda
            or gate.device != up.device
            or torch.cuda.current_device() != gate.device.index
        ):
            raise ValueError("expected contiguous BF16 Qwen2.5-7B MLP outputs on the active GPU")
        out = torch.empty_like(gate)
        key = (gate.device, gate.numel())
        # Offset views can be contiguous but violate the JIT alignment assumptions.
        x, y, z = gate.data_ptr(), up.data_ptr(), out.data_ptr()
        if not (x and y and z):
            raise ValueError("expected nonempty GPU storage")
        aligned = not ((x | y | z) & 15)
        run = runners.get(key) if aligned else None
        if run is None:
            import triton

            grid = (gate.numel() // 256, 1, 1)
            compiled = _kernel()[grid](gate, up, out, **_OPTIONS)
            if triton.__version__.startswith("3.4.") and aligned and len(runners) < 16:
                runners[key] = compiled[grid]
        else:
            # The Triton 3.4 CUDA and HIP launchers accept device addresses.
            # The tensors stay live here, and the launcher retains no pointers.
            run(x, y, z)
        swiglu.calls += 1
        return out

    decode_device = decode_run = None

    def decode_inplace(gate, up):
        """Consume a disposable gate projection. DirectOps owns both fresh linear outputs."""
        nonlocal decode_device, decode_run
        if torch.is_grad_enabled():
            raise RuntimeError("SwiGLU requires inference mode")
        if (
            gate.shape != (1, 18944)
            or up.shape != (1, 18944)
            or gate.dtype != torch.bfloat16
            or up.dtype != torch.bfloat16
            or not gate.is_contiguous()
            or not up.is_contiguous()
            or gate.is_neg()
            or up.is_neg()
            or not gate.is_cuda
            or up.device != gate.device
            or torch.cuda.current_device() != gate.device.index
        ):
            raise ValueError("expected two BF16 Qwen2.5-7B decode projection outputs")
        x, y = gate.data_ptr(), up.data_ptr()
        if not (x and y):
            raise ValueError("expected nonempty GPU storage")
        if abs(x - y) < 2 * 18944:
            raise ValueError("overlapping SwiGLU projections")
        aligned = not ((x | y) & 15)
        if aligned and decode_run is not None and decode_device == gate.device:
            decode_run(x, y, None)
        else:
            import triton

            grid = (74, 1, 1)
            compiled = _kernel()[grid](gate, up, None, **_OPTIONS)
            if triton.__version__.startswith("3.4.") and aligned:
                decode_device = gate.device
                decode_run = compiled[grid]
        swiglu.calls += 1
        return gate

    swiglu.calls = 0
    swiglu._decode = swiglu
    swiglu._decode_inplace = decode_inplace
    return swiglu


def offline_compile(target, *, inplace=False):
    """Build the fixed BF16 activation kernel without a GPU launch."""
    import triton
    from triton.compiler import ASTSource

    signature = dict.fromkeys(("GATE", "UP", "OUT"), "*bf16")
    if inplace:
        signature["OUT"] = "constexpr"
    source = ASTSource(_kernel(), signature=signature, constexprs={"OUT": None} if inplace else {})
    return triton.compile(source, target=target, options=_OPTIONS)
