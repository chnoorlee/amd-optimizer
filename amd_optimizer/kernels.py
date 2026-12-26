"""Inference-only Triton residual addition and RMSNorm, with a PyTorch oracle."""

import math
from dataclasses import dataclass
from functools import lru_cache

import torch

# Keep each tile small enough to avoid very large unrolled reductions.
_MAX_TILE = 16384
_FP32 = torch.finfo(torch.float32)


@dataclass(frozen=True)
class Config:
    rows_per_program: int
    num_warps: int

    def __post_init__(self):
        for field, value in (
            ("rows_per_program", self.rows_per_program),
            ("num_warps", self.num_warps),
        ):
            if type(value) is not int or value not in (1, 2, 4, 8):
                raise ValueError(f"{field} must be 1, 2, 4 or 8")

    def key(self) -> str:
        return f"r{self.rows_per_program}_w{self.num_warps}"

    def features(self):
        return math.log2(self.num_warps), math.log2(self.rows_per_program)


def _block_width(width: int) -> int:
    if type(width) is not int or not 1 <= width <= _MAX_TILE:
        raise ValueError(f"hidden width must be an integer in [1, {_MAX_TILE}]")
    return 1 << (width - 1).bit_length()


def candidates(width: int, backend: str, wave_size: int) -> list[Config]:
    """Search around 32 padded elements per lane, accounting for wave size."""
    block = _block_width(width)
    if backend not in ("rocm", "cuda"):
        raise ValueError("backend must be rocm or cuda")
    if type(wave_size) is not int or wave_size not in ((32, 64) if backend == "rocm" else (32,)):
        raise ValueError(f"unsupported wave_size for {backend}: {wave_size}")
    options = []
    for rows in (1, 2, 4, 8):
        tile = rows * block
        if tile > _MAX_TILE:
            break
        target = min(8, max(1, tile // (wave_size * 32)))
        for warps in (target, target // 2, target * 2):
            if 1 <= warps <= 8:
                options.append(Config(rows, warps))
    return options


def reference(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
    """Round the residual sum in the source dtype before the FP32 reduction."""
    summed = x + residual
    values = summed.float()
    inv_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    return (values * inv_rms * weight.float()).to(x.dtype), summed


@lru_cache(maxsize=1)
def _kernel():
    # Triton resolves its language namespace from the JIT function's globals.
    global tl
    try:
        import triton
        import triton.language as tl
    except ImportError as exc:
        raise RuntimeError("fused requires Triton for the installed GPU backend") from exc

    @triton.jit
    def add_rmsnorm(
        X,
        RESIDUAL,
        WEIGHT,
        OUTPUT,
        SUMMED,
        n_rows,
        eps,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BLOCK)
        offsets = rows[:, None] * WIDTH + cols[None, :]
        valid = (rows[:, None] < n_rows) & (cols[None, :] < WIDTH)
        x = tl.load(X + offsets, mask=valid, other=0.0)
        res = tl.load(RESIDUAL + offsets, mask=valid, other=0.0)
        summed = (x.to(tl.float32) + res.to(tl.float32)).to(x.dtype)
        tl.store(SUMMED + offsets, summed, mask=valid)
        values = summed.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(values * values, axis=1) / WIDTH + eps)
        weight = tl.load(WEIGHT + cols, mask=cols < WIDTH, other=0.0).to(tl.float32)
        output = values * inv_rms[:, None] * weight[None, :]
        tl.store(OUTPUT + offsets, output, mask=valid)

    return add_rmsnorm


def fused(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    config: Config,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (normalized, summed) for contiguous CUDA/ROCm FP16 or BF16 tensors."""
    if x.ndim < 2 or x.shape != residual.shape or weight.shape != (x.shape[-1],):
        raise ValueError(
            "expected x and residual shaped [..., rows, width] and weight shaped [width]"
        )
    width = x.shape[-1]
    block = _block_width(width)
    if block * config.rows_per_program > _MAX_TILE:
        raise ValueError("tile too large for this width, choose a config from candidates()")
    if (
        x.dtype not in (torch.float16, torch.bfloat16)
        or x.dtype != residual.dtype
        or x.dtype != weight.dtype
    ):
        raise TypeError("all inputs must have the same FP16 or BF16 dtype")
    if not all(t.is_contiguous() and not t.is_neg() for t in (x, residual, weight)):
        raise ValueError("inputs must be contiguous with no lazy negation")
    if not _FP32.tiny <= eps <= _FP32.max:
        raise ValueError("eps must be a positive, finite, normal FP32 value")
    if torch.is_grad_enabled() and (
        x.requires_grad or residual.requires_grad or weight.requires_grad
    ):
        raise RuntimeError("fused supports inference only, use torch.inference_mode()")
    if not x.is_cuda or x.device != residual.device or x.device != weight.device:
        raise ValueError("all inputs must reside on the same CUDA or ROCm GPU")

    n_rows = x.numel() // width
    normalized, summed = torch.empty_like(x), torch.empty_like(x)
    if n_rows:
        rows = config.rows_per_program
        grid = ((n_rows + rows - 1) // rows,)
        with torch.cuda.device(x.device):
            _kernel()[grid](
                x,
                residual,
                weight,
                normalized,
                summed,
                n_rows,
                float(eps),
                WIDTH=width,
                BLOCK=block,
                ROWS=rows,
                num_warps=config.num_warps,
            )
    return normalized, summed
