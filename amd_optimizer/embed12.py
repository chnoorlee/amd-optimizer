"""Lossless BF16 lookup for the private, untied Qwen2.5-7B input table."""
from functools import lru_cache

import torch

from .single11 import _capture


@lru_cache(maxsize=1)
def kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _lookup12(Ids, W, P, Signs, Bad, Out, N: tl.constexpr):
        # One CTA per 512 features. All lanes take the same side-table branch.
        pid = tl.program_id(0)
        pos, stripe = pid // 7, pid % 7
        token = tl.load(Ids + pos)
        valid = (token >= 0) & (token < N)
        tl.device_assert(valid, "embedding index out of range")
        row = tl.where(valid, token, 0).to(tl.int32)
        lane = tl.arange(0, 64)
        col = stripe * 512 + lane
        dst = Out + pos * 3584 + col
        side = tl.load(Bad + row)
        if side > 0:
            src = W + (side - 1) * 3584 + col
            for i in tl.static_range(8):
                raw = tl.load(src + i * 64).to(tl.uint16, bitcast=True)
                tl.store(dst + i * 64, tl.where(valid, raw, 0))
        else:
            plane: tl.constexpr = N * 448
            off = (stripe * N + row) * 64 + lane
            a = tl.load(P + off)
            b = tl.load(P + off + plane)
            c = tl.load(P + off + 2 * plane)
            sign = tl.load(Signs + off).to(tl.uint32)
            for i in tl.static_range(8):
                if i < 2:
                    bits = a >> (i * 12)
                elif i == 2:
                    bits = (a >> 24) | (b << 8)
                elif i < 5:
                    bits = b >> (i * 12 - 32)
                elif i == 5:
                    bits = (b >> 28) | (c << 4)
                else:
                    bits = c >> (i * 12 - 64)
                word = 0x3000 | (bits & 4095) | ((sign << (15 - i)) & 0x8000)
                tl.store(dst + i * 64, tl.where(valid, word, 0))

    return _lookup12


class _Embedding(torch.nn.Module):
    """Fixed inference lookup. Only the requested token rows are decoded."""

    def __init__(self, weight, padding_idx):
        super().__init__()
        if (not torch.is_inference_mode_enabled() or weight.ndim != 2
                or weight.size(1) != 3584 or not 0 < weight.size(0) <= 152064
                or weight.size(0) % 8 or weight.dtype != torch.bfloat16
                or not weight.is_cuda or weight.device.index != torch.cuda.current_device()
                or not weight.is_contiguous() or weight.is_neg() or not weight.data_ptr()):
            raise ValueError("expected a contiguous BF16 embedding on the active GPU")
        self.num_embeddings, self.embedding_dim = weight.shape
        self.padding_idx = padding_idx
        args, self.side_rows = _capture((weight,), 64, 1)
        self.packed_bytes = sum(t.nbytes for t in args)
        for name, tensor in zip(("table", "packed", "signs", "side"), args, strict=True):
            self.register_buffer(name, tensor, persistent=False)
        # Preserve device and dtype queries on the retired parameter, as for LM Head.
        self.weight = torch.nn.Parameter(weight.new_empty(0), requires_grad=False)
        self.eval()

    def forward(self, input):
        """Token IDs are range-checked by the plan's history scatter.

        Also guard device accesses locally. Invalid indices in a standalone
        lookup yield a zero vector in release builds, or assert in debug mode.
        """
        if (self.training or torch.is_grad_enabled() or input.device != self.table.device
                or input.device.index != torch.cuda.current_device()
                or input.dtype not in (torch.int64, torch.int32)
                or input.is_neg() or not input.is_contiguous() or not input.data_ptr()
                or not 0 < input.numel() <= 4096):
            raise ValueError("expected contiguous token IDs on the active inference device")
        out = self.table.new_empty((*input.shape, self.embedding_dim))
        kernel()[(input.numel() * 7,)](
            input, self.table, self.packed, self.signs, self.side, out.view(torch.uint16),
            self.num_embeddings, num_warps=1, num_stages=1,
        )
        return out


def convert(model):
    """Replace the untied input table only after checking every BF16 bit."""
    old = model.model.embed_tokens
    if (model.training or model.config.tie_word_embeddings or type(old) is not torch.nn.Embedding
            or old.training or old.weight.shape != (152064, 3584) or old.max_norm is not None
            or old._forward_hooks or old._forward_pre_hooks or "forward" in vars(old)
            or old.weight.data_ptr() == model.lm_head.weight.data_ptr()):
        raise ValueError("expected the original untied Qwen2.5-7B embedding")
    lookup = _Embedding(old.weight, old.padding_idx)
    device = old.weight.device
    correct = torch.ones((), device=device, dtype=torch.bool)
    for start in range(0, lookup.num_embeddings, 1024):
        end = min(start + 1024, lookup.num_embeddings)
        ids = torch.arange(start, end, device=device)
        actual = lookup(ids).view(torch.int16)
        correct &= (actual == old.weight[start:end].view(torch.int16)).all()
    if not correct.item():
        raise RuntimeError("input embedding changed BF16 bits during packing")
    model.model.embed_tokens = lookup
    return dict(bytes=lookup.packed_bytes, side_rows=lookup.side_rows,
                checked=lookup.num_embeddings, checked_bytes=old.weight.nbytes)
