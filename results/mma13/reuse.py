"""Probe longer M tiles in isolation. No scheduling or graph changes."""
import argparse
import hashlib
import os
from pathlib import Path
import random
from statistics import median

import torch
from torch.nn import functional as F
import triton
from triton.runtime.errors import OutOfResources

from amd_optimizer import gemm13, layout13
from amd_optimizer.storage import write_json
from results.direct12 import micro as prior
from results.mma13 import once

SEED = 130256
M = 2033


def probe(kind, tensors):
    gate = kind == "gate"
    weights = [tensors[k] for k in (("gate", "up") if gate else ("down",))]
    op = layout13.Projection(kind, *weights)
    x = torch.randn(1, M, op.shape[1], dtype=torch.bfloat16, device="cuda")
    if gate:
        expected = F.silu(F.linear(x, weights[0])) * F.linear(x, weights[1])
    else:
        residual = torch.randn(1, M, 3584, dtype=torch.bfloat16, device="cuda")
        expected = residual + F.linear(x, weights[0])
    kernel = gemm13.kernels()[0 if gate else 1]
    y = torch.empty_like(expected)
    args = (x, *gemm13._args(op), *((residual,) if not gate else ()), y)
    opts = dict(enable_fp_fusion=False) if gate else {}
    entries = []
    methods = {}
    # Keep the projected width fixed first. Narrow tiles free accumulator
    # registers as M grows, at the cost of more blocks along N.
    configs = [(256, 32, 4), (512, 32, 8), (512, 16, 4), (1024, 16, 8), (2048, 16, 16)]
    probes = [(a, c, w, False) for a, c, w in configs]
    probes.extend((2048, 16, w, True) for w in (16, 32))
    # Match the fixed diagnostic signature. R is unused for gate and U,
    # UP and US are unused for down.
    once_args = (*args[:-1], y, y, True) if gate else (*args[:4], *args[1:4], *args[4:], False)
    for a, cols, warps, reverse in probes:
        b = cols // 2 if gate else cols
        n = (M + a - 1) // a
        blocks = n * (op.shape[0] // b)
        grid = (blocks,) if gate else (blocks, 1)
        row = dict(tokens=a, width=b, warps=warps, m_tiles=n, reverse=reverse)
        entries.append(row)

        def run(grid=grid, a=a, b=b, warps=warps, reverse=reverse):
            if reverse:
                return once._once13[grid](*once_args, num_warps=warps, num_stages=1, **opts)
            return kernel[grid](*args, M, a, b, num_warps=warps, num_stages=1, **opts)

        try:
            y.fill_(float("nan"))
            compiled = run()
        except OutOfResources as exc:
            row.update(status="resource_limit", required=exc.required,
                       limit=exc.limit, resource=exc.name)
            print(kind, row, flush=True)
            continue
        mismatches = (y.view(torch.int16) != expected.view(torch.int16)).sum().item()
        row.update(bit_mismatches=mismatches, shared=compiled.metadata.shared,
                   n_regs=compiled.n_regs, n_spills=compiled.n_spills)
        if mismatches:
            row.update(status="rejected")
        else:
            row.update(status="ok")
            methods[len(entries) - 1] = run
        print(kind, row, flush=True)

    for run in methods.values():
        for _ in range(4):
            run()
    trials = []
    rng = random.Random(SEED)
    for _ in range(8):
        order = list(methods)
        rng.shuffle(order)
        trials.append([dict(index=i, us=prior.elapsed_us(methods[i])) for i in order])
    for i in methods:
        entries[i]["median_us"] = median(item["us"] for trial in trials for item in trial
                                         if item["index"] == i)
    return dict(op=kind, configs=entries, samples=trials)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    tensors, hashes = prior.weights(args.model)
    torch.manual_seed(SEED)
    rows = [probe(kind, tensors) for kind in ("gate", "down")]
    code = [Path(__file__), *(Path(m.__file__) for m in (prior, gemm13, layout13, once))]
    sources = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for p in code}
    write_json(args.out, dict(cases=rows, mode="layer0_tile_sweep", graph=False, length=M,
                              repeats=prior.REPEATS, seed=SEED, weights_sha256=hashes,
                              card=os.getenv("CARD"), torch=torch.__version__, triton=triton.__version__,
                              device=torch.cuda.get_device_name(), sources=sources))


if __name__ == "__main__":
    main()
