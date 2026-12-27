"""Single-row-tile QKV prefill for short Qwen2.5-7B prompts."""
import torch

from . import attention15
from .attention13 import SIZES, _check


# Keep 288 programs and 1024 output elements per program. Unlike the 32x32
# layout, each program unpacks its 16 columns for the entire short prompt.
SHORT = (52, 64)
TILE = (64, 16, 4, 2)
OPTIONS = dict(num_warps=TILE[2], num_stages=TILE[3], enable_fp_fusion=False)


def prefill(x, op):
    """Keep v15's Q and K/V rounding and bias order, changing only tile geometry."""
    if not isinstance(op, attention15._Projection) or op.n != sum(SIZES) or not op.biases:
        raise ValueError("expected a packed v15 QKV projection")
    if not isinstance(x, torch.Tensor) or x.ndim != 3 or x.size(1) < 1:
        raise ValueError("expected one nonempty prompt")
    m = x.size(1)
    if m not in SHORT or x.data_ptr() % 16 or any(b.data_ptr() % 16 for b in op.biases):
        return op.prefill(x)
    op._validate()
    _check(x, (1, m, 3584), op.device)
    w, p, signs, side = op.args
    out = tuple(x.new_empty((1, m, width)) for width in SIZES)
    a, b = TILE[:2]
    attention15.kernel()[(op.n // b,)](
        x, w, p, signs.view(torch.uint16), side, *op.biases, *out,
        m, op.n, a, b, bool(op.side_rows), **OPTIONS)
    op.gemm_calls += 1
    return out
