"""The two benchmark workloads and a narrowly scoped FX graph rewrite."""

import math
import operator
import sys

import torch
from torch import fx, nn
from torch.nn import functional as F

from .kernels import Config, fused


class AddNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)

    def forward(self, x, residual):
        summed = x + residual
        return self.norm(summed), summed


class SwiGLUBlock(AddNorm):
    """Feed-forward sublayer only. No attention, KV cache or language model."""

    def __init__(self, width: int, inner: int):
        super().__init__(width)
        self.gate_up = nn.Linear(width, 2 * inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)

    def forward(self, x, residual):
        y, summed = super().forward(x, residual)
        gate, up = self.gate_up(y).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up), summed


class _FusedAddNorm(nn.Module):
    def __init__(self, norm: nn.RMSNorm, config: Config):
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.eps
        self.config = config

    def forward(self, x, residual):
        return fused(x, residual, self.weight, self.eps, self.config)


def fuse_add_norm(model: nn.Module, config: Config) -> fx.GraphModule:
    """Fuse a single direct input sum and affine RMSNorm in an inference graph.

    Only for side-effect-free models with two matching contiguous input tensors.
    Fail closed on unsupported patterns. The original module remains available.
    """
    if any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules()):
        raise ValueError("requires eval mode without forward hooks")
    gm = fx.symbolic_trace(model)
    graph = gm.graph
    matches = []
    for node in graph.nodes:
        if node.op != "call_module" or len(node.args) != 1 or node.kwargs:
            continue
        norm = gm.get_submodule(node.target)
        if (
            type(norm) is not nn.RMSNorm
            or norm.weight is None
            or len(norm.normalized_shape) != 1
            or norm.eps is None
            or not math.isfinite(norm.eps)
            or norm.eps <= 0
        ):
            continue
        add = node.args[0]
        if (
            isinstance(add, fx.Node)
            and add.op == "call_function"
            and add.target in (operator.add, torch.add)
            and not add.kwargs
            and len(add.args) == 2
            and add.next is node
            and all(isinstance(a, fx.Node) and a.op == "placeholder" for a in add.args)
        ):
            matches.append((node, add, norm))
    if len(matches) != 1:
        raise ValueError("expected one direct input add followed by a 1D affine RMSNorm")
    node, add, norm = matches[0]
    if sum(n.op == "call_module" and n.target == node.target for n in graph.nodes) != 1:
        raise ValueError("shared RMSNorm module is unsupported")
    gm.set_submodule(node.target, _FusedAddNorm(norm, config).eval())
    with graph.inserting_before(add):
        pair = graph.call_module(node.target, args=add.args)
        normalized = graph.call_function(operator.getitem, (pair, 0))
        residual = graph.call_function(operator.getitem, (pair, 1))
    node.replace_all_uses_with(normalized)
    graph.erase_node(node)
    add.replace_all_uses_with(residual)
    graph.erase_node(add)
    graph.lint()
    gm.recompile()
    return gm


def variants(model, config):
    methods = {"native": model}
    try:
        methods["compile"] = torch.compile(model, fullgraph=True, dynamic=False)
    except Exception as exc:
        print(f"torch.compile unavailable: {exc}", file=sys.stderr)
    if config is not None:
        methods["fused"] = fuse_add_norm(model, config)
    return methods
