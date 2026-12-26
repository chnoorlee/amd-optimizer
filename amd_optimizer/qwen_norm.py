"""Inference-only Qwen2 RMSNorm preserving low-precision rounding before scaling."""

from functools import lru_cache

import torch

from .kernels import _block_width


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _norm(
        X,
        WEIGHT,
        MEAN,
        OUT,
        eps,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        NATIVE_MEAN: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        offsets = row * WIDTH + cols
        valid = cols < WIDTH
        x = tl.load(X + offsets, mask=valid, other=0.0).to(tl.float32)
        w = tl.load(WEIGHT + cols, mask=valid, other=0.0)
        if NATIVE_MEAN:
            variance = tl.load(MEAN + row)
        else:
            variance = tl.sum(x * x, axis=0) * (1.0 / WIDTH)
        # Qwen casts before multiplying by the learned weight. Changing this
        # boundary can amplify small errors over many decoder layers.
        unit = (x * tl.rsqrt(variance + eps)).to(w.dtype)
        tl.store(OUT + offsets, unit.to(tl.float32) * w.to(tl.float32), mask=valid)

    return _norm


def _options(block):
    return dict(num_warps=4 if block <= 2048 else 8, num_stages=1, enable_fp_fusion=False)


def make_norm(module, *, native_mean=False):
    """Bind forward(hidden_states) to an eval-mode Qwen2 norm on one active GPU.

    With native_mean=True, PyTorch retains its reduction order while Triton
    fuses the inverse RMS, normalization, rounding and weight multiplication.
    The cached launcher holds no tensors and uses the calling stream each time.
    """
    weight = module.weight
    if weight.ndim != 1 or weight.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("expected a one-dimensional FP16 or BF16 norm weight")
    width = weight.numel()
    block = _block_width(width)
    eps = float(module.variance_epsilon)
    if not torch.finfo(torch.float32).tiny <= eps <= torch.finfo(torch.float32).max:
        raise ValueError("invalid RMSNorm epsilon")
    if module.training or not weight.is_cuda or not weight.is_contiguous() or weight.is_neg():
        raise ValueError("expected an eval-mode norm with a contiguous GPU weight")
    if type(native_mean) is not bool:
        raise TypeError("native_mean must be a bool")

    import triton

    kernel = _kernel()
    options = _options(block)
    device, dtype = weight.device, weight.dtype
    storage = weight.data_ptr()
    # The argument convention of the compiled launcher is version-sensitive.
    cache_launch = triton.__version__.startswith("3.4.")
    runners = {}

    def forward(hidden_states, *, squares=None):
        if torch.is_grad_enabled() or module.training:
            raise RuntimeError("Qwen norm requires eval and inference mode")
        x = hidden_states
        if (
            x.ndim != 3
            or x.shape[0] != 1
            or x.shape[2] != width
            or not 0 < x.numel() < 2**31
            or x.device != device
            or x.dtype != dtype
            or not x.is_contiguous()
            or x.is_neg()
            or torch.cuda.current_device() != device.index
        ):
            raise ValueError("expected contiguous [1, tokens, width] on the active norm GPU")
        validate_bound_weight()
        rows = x.shape[1]
        out = torch.empty_like(x)
        # In the fully fused variant MEAN is an unused pointer.
        if squares is not None:
            if (
                not native_mean
                or squares.dtype != torch.float32
                or squares.device != device
                or squares.shape != x.shape
                or not squares.is_contiguous()
            ):
                raise ValueError("expected matching FP32 squares for native mean")
            mean = squares.mean(-1)
        else:
            mean = x.float().square().mean(-1) if native_mean else x
        args = (x, weight, mean, out, eps, width, block, native_mean)
        # The JIT may specialize for aligned inputs. Offset views must never
        # reuse a launch compiled with stronger alignment guarantees.
        aligned = not ((x.data_ptr() | weight.data_ptr() | mean.data_ptr() | out.data_ptr()) & 15)
        run = runners.get(rows) if aligned else None
        if run is not None:
            run(*args)
        else:
            grid = (rows, 1, 1)
            compiled = kernel[grid](*args, **options)
            if cache_launch and aligned and len(runners) < 16:
                runners[rows] = compiled[grid]
        forward.calls += 1
        return out

    def validate_bound_weight():
        # Hoist the immutable part of the checks out of single-token decoding.
        if (
            module.weight is not weight
            or module.variance_epsilon != eps
            or weight.shape != (width,)
            or weight.device != device
            or weight.dtype != dtype
            or weight.data_ptr() != storage
            or not weight.is_contiguous()
            or weight.is_neg()
            or torch.cuda.current_device() != device.index
        ):
            raise ValueError("norm changed after binding")

    def decode(x):
        # Private to a checked, single-owner DirectOps activation. The full
        # path handles cold launches and unsupported layouts/versions.
        run = runners.get(1)
        if (
            run is None
            or not native_mean
            or x.shape != (1, 1, width)
            or x.device != device
            or x.dtype != dtype
            or not x.is_contiguous()
            or x.is_neg()
            or torch.is_grad_enabled()
            or x.data_ptr() & 15
        ):
            return forward(x)
        # x is low precision. float() always creates a private temporary.
        mean = x.float().square_().mean(-1)
        out = torch.empty_like(x)
        run(x, weight, mean, out, eps, width, block, True)
        forward.calls += 1
        return out

    forward._validate = validate_bound_weight
    forward._decode = decode
    forward.calls = 0
    return forward


def offline_compile(target, dtype, width, native_mean=False):
    """Generate a Qwen norm binary for a Triton target without GPU execution."""
    if dtype not in ("fp16", "bf16") or type(native_mean) is not bool:
        raise ValueError("expected fp16 or bf16 and a boolean native_mean")
    block = _block_width(width)
    import triton
    from triton.compiler import ASTSource

    signature = dict.fromkeys(("X", "WEIGHT", "MEAN", "OUT"), "*" + dtype)
    if native_mean:
        signature["MEAN"] = "*fp32"
    constants = dict(WIDTH=width, BLOCK=block, NATIVE_MEAN=native_mean)
    signature.update(eps="fp32")
    signature.update(dict.fromkeys(constants, "constexpr"))
    source = ASTSource(_kernel(), signature=signature, constexprs=constants)
    return triton.compile(source, target=target, options=_options(block))
