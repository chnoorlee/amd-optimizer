"""Row-wise, inference-only softmax for contiguous FP16 and BF16 tensors."""

from functools import lru_cache

import torch
from torch import nn

from .kernels import Config, _MAX_TILE, _block_width, candidates

__all__ = ["Config", "TritonSoftmax", "candidates", "offline_compile", "softmax"]


def _constants(width, config):
    if type(config) is not Config:
        raise TypeError("expected a Config from softmax.candidates()")
    block = _block_width(width)
    if block * config.rows_per_program > _MAX_TILE:
        raise ValueError("tile too large for this width, select a compatible configuration")
    return dict(WIDTH=width, BLOCK=block, ROWS=config.rows_per_program)


def _grid(n_rows, rows):
    # Split large batches of short rows across a second launch dimension.
    programs = (n_rows + rows - 1) // rows
    y = 1 + (programs - 1) // (1 << 22)
    if y > 65535:
        raise ValueError("too many rows for the launch grid")
    return (programs + y - 1) // y, y


@lru_cache(maxsize=1)
def _kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def row_softmax(X, Y, n_rows, WIDTH: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr):
        group = tl.program_id(1).to(tl.int64) * tl.num_programs(0) + tl.program_id(0)
        rows = group * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, BLOCK)
        offsets = rows[:, None] * WIDTH + cols[None, :]
        valid = (rows[:, None] < n_rows) & (cols[None, :] < WIDTH)
        x = tl.load(X + offsets, mask=valid, other=-float("inf")).to(tl.float32)
        maximum = tl.max(x, axis=1)
        numerator = tl.exp(x - maximum[:, None])
        denominator = tl.sum(numerator, axis=1)
        tl.store(Y + offsets, numerator / denominator[:, None], mask=valid)

    return row_softmax


def softmax(x: torch.Tensor, config: Config) -> torch.Tensor:
    """Compute softmax over the last dimension, accumulating in FP32."""
    if not isinstance(x, torch.Tensor) or x.ndim < 1 or not x.numel():
        raise ValueError("expected a nonempty tensor with at least one dimension")
    width = x.shape[-1]
    constants = _constants(width, config)
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("expected FP16 or BF16 input")
    if not x.is_contiguous() or x.is_neg():
        raise ValueError("expected contiguous input without lazy negation")
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("softmax supports inference only, use torch.inference_mode()")
    if not x.is_cuda:
        raise ValueError("expected input on a ROCm or CUDA GPU")
    n_rows = x.numel() // width
    grid = _grid(n_rows, config.rows_per_program)
    y = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _kernel()[grid](x, y, n_rows, **constants, num_warps=config.num_warps, num_stages=1)
    return y


class TritonSoftmax(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config

    def forward(self, x):
        return softmax(x, self.config)


def offline_compile(target, dtype, width, config):
    """Compile a representative dynamic row count without launching the kernel."""
    if dtype not in ("fp16", "bf16"):
        raise ValueError("expected fp16 or bf16 dtype")
    constants = _constants(width, config)
    import triton
    from triton.compiler import ASTSource

    signature = dict(X="*" + dtype, Y="*" + dtype, n_rows="i32")
    signature.update(dict.fromkeys(constants, "constexpr"))
    source = ASTSource(_kernel(), signature=signature, constexprs=constants)
    return triton.compile(
        source, target=target, options={"num_warps": config.num_warps, "num_stages": 1}
    )
