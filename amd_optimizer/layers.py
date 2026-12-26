"""PyTorch reference modules and fixed inference replacements."""

import torch
from torch import nn
from torch.nn import functional as F

from . import attention, gemm


class CausalAttention(nn.Module):
    """No padding or dropout. Cached prefix tokens are to the left of the queries."""

    def forward(self, q, k, v):
        attention._validate_attention(q, k, v)
        nq, nk = q.size(-2), k.size(-2)
        mask = None
        if 1 < nq < nk:
            mask = torch.ones((nq, nk), device=q.device, dtype=torch.bool).tril(nk - nq)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=nq == nk, enable_gqa=q.size(1) != k.size(1)
        )


class TritonAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, q, k, v):
        return attention.causal(q, k, v, self.config)


class TritonLinear(nn.Module):
    def __init__(self, linear, config):
        super().__init__()
        self.weight = linear.weight
        self.config = config

    def forward(self, x):
        return gemm.linear(x, self.weight, self.config)
