"""Calibrate vendor and Triton projections separately, then remeasure combinations."""

from dataclasses import dataclass
from functools import partial

import torch
from torch.nn import functional as F

from . import gemm
from .bench import evaluate, search


def choose(measurements, min_gain):
    """Keep eager if no verified substitute saves more than min_gain of its latency."""
    if not 0 <= min_gain < 1:
        raise ValueError("min_gain must be in [0, 1)")
    if not measurements["native"]["valid"]:
        raise RuntimeError("native calibration failed, cannot validate substitutions")
    valid = {name: record["median_us"] for name, record in measurements.items() if record["valid"]}
    best = min(valid, key=valid.get)
    return best if valid[best] < valid["native"] * (1 - min_gain) else "native"


def gate(x, weight):
    left, right = F.linear(x, weight).chunk(2, dim=-1)
    return F.silu(left) * right


def tune_linear(x, weight, device, protocol, gated=False, hint=None):
    n, k = weight.shape
    space = gemm.candidates(x.numel() // k, n, k, device["backend"], device["wave_size"], gated)
    expected = (gate if gated else F.linear)(x, weight)
    return search(
        space,
        lambda cfg: partial(gemm.linear, config=cfg, gated=gated),
        (x, weight),
        expected,
        protocol,
        hint,
    )


@dataclass(frozen=True)
class ProjectionPair:
    gate_cfg: gemm.Config | None = None
    down_cfg: gemm.Config | None = None

    def __call__(self, x, packed_weight, down_weight):
        hidden = (
            gate(x, packed_weight)
            if self.gate_cfg is None
            else gemm.linear(x, packed_weight, self.gate_cfg, gated=True)
        )
        if self.down_cfg is None:
            return F.linear(hidden, down_weight)
        return gemm.linear(hidden, down_weight, self.down_cfg)


@torch.inference_mode()
def select_pair(x, packed_weight, down_weight, device, protocol, *, hints=None, min_gain=0.03):
    """Pick a fixed pair on a representative example. Tuning results are not held-out."""
    hints = hints or {}
    gate_cfg, gate_history = tune_linear(
        x, packed_weight, device, protocol, True, hints.get("gate")
    )
    hidden = gate(x, packed_weight)
    down_cfg, down_history = tune_linear(
        hidden, down_weight, device, protocol, False, hints.get("down")
    )
    methods = {"native": ProjectionPair()}
    if gate_cfg:
        methods["gate"] = ProjectionPair(gate_cfg)
    if down_cfg:
        methods["down"] = ProjectionPair(None, down_cfg)
    if gate_cfg and down_cfg:
        methods["both"] = ProjectionPair(gate_cfg, down_cfg)
    records = evaluate(
        methods, (x, packed_weight, down_weight), F.linear(hidden, down_weight), protocol
    )
    best = choose(records, min_gain)
    return methods[best], dict(
        gate=gate_history, down=down_history, combinations=records, selected=best, min_gain=min_gain
    )


class ProjectedBlock(torch.nn.Module):
    """Wrap the original sublayer without copying or changing its weights."""

    def __init__(self, block, pair, norm_cfg=None):
        super().__init__()
        self.block = block
        self.pair = pair
        self.norm_cfg = norm_cfg

    def forward(self, x, residual):
        if self.norm_cfg is None:
            summed = x + residual
            normalized = self.block.norm(summed)
        else:
            from .kernels import fused

            norm = self.block.norm
            normalized, summed = fused(x, residual, norm.weight, norm.eps, self.norm_cfg)
        return self.pair(normalized, self.block.gate_up.weight, self.block.down.weight), summed


def block_variants(block, args, norm_cfg, device, protocol, *, hints=None):
    """Expose the optimized projections with and without the residual fusion."""
    x = block.norm(args[0] + args[1])
    pair, history = select_pair(
        x,
        block.gate_up.weight,
        block.down.weight,
        device,
        protocol,
        hints=hints,
        min_gain=protocol["min_gain"],
    )
    methods = {"pair": ProjectedBlock(block, pair).eval()}
    if norm_cfg:
        methods["combined"] = ProjectedBlock(block, pair, norm_cfg).eval()
    return methods, history
