"""Layer-zero Qwen MLP weights and synthetic BF16 activations, CUDA events only.

The long prompt includes a control that changes only the token tile of v13.
M tile counts describe logical weight reuse, not measured DRAM traffic.
"""

import argparse
import hashlib
import itertools
import os
from pathlib import Path
import random
from statistics import median

import torch
from torch.nn import functional as F
import triton

from amd_optimizer import gemm12, gemm13, layout13, qwen_down9, single11
from amd_optimizer.storage import write_json
from results.direct12 import micro as prior

SEED = prior.SEED
WARMUP = 12


def run_128(x, op, residual):
    """Launch the same long-prompt kernel as production without changing shared settings."""
    m = x.shape[1]
    gate = op.kind == "gate"
    _, b, warps, stages = (gemm13.GATE if gate else gemm13.DOWN)[True]
    n, a = op.shape[0], 128
    y = x.new_empty((1, m, n))
    blocks = ((m + a - 1) // a) * (n // b)
    if gate:
        gemm13.kernels()[0][(blocks,)](
            x, *gemm13._args(op), y, m, a, b, num_warps=warps, num_stages=stages,
            enable_fp_fusion=False)
    else:
        gemm13.kernels()[1][(blocks, 1)](
            x, *gemm13._args(op), residual, y, m, a, b, num_warps=warps, num_stages=stages)
    return y


def config(m, params):
    a, b, warps, stages = params
    return dict(tokens_per_cta=a, projected_cols_per_cta=b, warps=warps, stages=stages,
                m_tiles_per_weight_block=(m + a - 1) // a)


def trial(m, old, new, tensors):
    def rand(k):
        return torch.randn(1, m, k, dtype=torch.bfloat16, device="cuda")

    x = rand(new.shape[1])
    long = m == 2033
    if new.kind == "gate":
        residual = None
        reference = F.silu(F.linear(x, tensors["gate"])) * F.linear(x, tensors["up"])
        methods = {"v12": lambda: gemm12.gate_up(x, old),
                   "v13": lambda: gemm13.gate_up(x, new)}
        first, last = gemm12.GATE[long], gemm13.GATE[long]
    else:
        residual = rand(3584)
        reference = residual + F.linear(x, tensors["down"])
        methods = {"v12": lambda: gemm12.down_residual(x, old, residual),
                   "v13": lambda: gemm13.down_residual(x, new, residual)}
        first, last = gemm12.DOWN[long], gemm13.DOWN[long]

    tiles = {"v12": config(m, first), "v13": config(m, last)}
    if long:
        methods["v13_m128"] = lambda: run_128(x, new, residual)
        tiles["v13_m128"] = config(m, (128, *last[1:]))

    errors = {}
    for name, fn in methods.items():
        y = fn()
        if y.shape != reference.shape or y.dtype != reference.dtype:
            raise ValueError(f"{name} output shape or dtype mismatch")
        errors[name] = int((y.view(torch.int16) != reference.view(torch.int16)).sum().item())
    if any(errors.values()):
        raise ArithmeticError(f"{m} {new.kind} BF16 bit mismatches {errors}")

    for _ in range(WARMUP):
        for fn in methods.values():
            fn()
    orders = list(itertools.permutations(methods))
    orders *= 24 // len(orders)
    random.Random(SEED + m).shuffle(orders)
    samples = [dict(order=order, us={k: prior.elapsed_us(methods[k]) for k in order})
               for order in orders]
    medians = {k: median(s["us"][k] for s in samples) for k in methods}
    gains = {k: median(100 * (1 - s["us"]["v13"] / s["us"][k]) for s in samples)
             for k in methods if k != "v13"}
    print(m, new.kind, medians, gains, flush=True)
    return dict(length=m, op=new.kind, side_rows=new.side_rows, packed_bytes=new.packed_bytes,
                bit_mismatches=errors, tiles=tiles, median_us=medians,
                v13_paired_reduction_pct=gains, samples=samples)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    torch.manual_seed(SEED)
    tensors, hashes = prior.weights(args.model)
    cases = []
    for kind, slots in (("gate", ("gate", "up")), ("down", ("down",))):
        weights = [tensors[s] for s in slots]
        old = single11.Projection(kind, *weights)
        new = layout13.Projection(kind, *weights)
        if old.packed_bytes != new.packed_bytes or not torch.equal(old.args[-1], new.args[-1]):
            raise ArithmeticError(f"{kind} storage or side index changed")
        for op in (old, new):
            for i, slot in enumerate(slots):
                if not torch.equal(op.materialize(i).view(torch.int16), weights[i].view(torch.int16)):
                    raise ArithmeticError(f"weight round trip failed for {slot}")
        cases.extend(trial(m, old, new, tensors) for m in (52, 64, 2033))

    paths = [Path(__file__)] + [Path(mod.__file__) for mod in
                                (prior, gemm12, gemm13, layout13, single11, qwen_down9)]
    sources = {f"{p.parent.name}/{p.name}": hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}
    write_json(args.out, dict(mode="layer0_bf16_randn_cuda_events", graph=False, seed=SEED,
                              warmup=WARMUP, repeats=prior.REPEATS, card=os.getenv("CARD"),
                              torch=torch.__version__, triton=triton.__version__,
                              device=torch.cuda.get_device_name(), sources=sources,
                              weights_sha256=hashes, cases=cases))


if __name__ == "__main__":
    main()
