"""Replay the original single-layer tile search, one operation per process."""
import argparse
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from torch.nn import functional as F
from triton.runtime.errors import OutOfResources

from amd_optimizer import decode14, gemm14, gemm16
from results.direct12.micro import elapsed_us, weights


# The long sweep reports the combined gate + up width. The short sweep
# reports the width per projection, matching the two original search logs.
LONG = ((128, 64, 4), (64, 128, 4), (64, 64, 4), (128, 128, 8), (128, 128, 4),
        (64, 64, 2), (128, 64, 8), (256, 64, 8), (64, 256, 8))
SHORT = ((64, 16, 1), (64, 16, 2), (64, 16, 4), (64, 16, 8), (64, 32, 2), (64, 32, 4),
         (64, 32, 8), (64, 64, 4), (32, 16, 2), (32, 32, 2), (32, 32, 4), (32, 64, 4))


def bench(fn):
    for _ in range(4):
        fn()
    return round(median(elapsed_us(fn) for _ in range(5)), 2)


@torch.no_grad()
def sweep(model, kind, long):
    gate = kind == "gate"
    tensors, _ = weights(model)
    slots = ("gate", "up") if gate else ("down",)
    op = decode14.Projection(kind, *(tensors[k] for k in slots))
    torch.manual_seed(16000)
    m = 2033 if long else 64
    x = torch.randn((1, m, op.shape[1]), device="cuda", dtype=torch.bfloat16)
    r = x.new_empty(1, m, 3584).normal_()
    if gate:
        ref = F.silu(F.linear(x, tensors["gate"])) * F.linear(x, tensors["up"])
    else:
        ref = r + F.linear(x, tensors["down"])

    def run(mod):
        return mod.gate_up(x, op) if gate else mod.down_residual(x, op, r)

    print("old", bench(lambda: run(gemm14)))
    mod = gemm16 if long else gemm14
    tiles, stages = (LONG, (3, 2, 4)) if long else (SHORT, (1, 2))
    for a, b, warps in tiles:
        for depth in stages:
            width = b // 2 if long and gate else b
            if long and gate and gemm16.GATE_CHUNK % width:
                continue
            config = (a, width, warps, depth)
            if long:
                setting = patch.object(mod, kind.upper(), config)
            else:
                setting = patch.dict(getattr(mod, kind.upper()), {False: config})
            with setting:
                try:
                    y = run(mod)
                except OutOfResources as exc:
                    print(a, b, warps, depth, "skip", exc.required)
                    continue
                errors = (y.view(torch.int16) != ref.view(torch.int16)).count_nonzero().item()
                print(a, b, warps, depth, errors, bench(lambda: run(mod)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("length", choices=("short", "long"))
    parser.add_argument("kind", choices=("gate", "down"))
    parser.add_argument("--model", type=Path, default=os.getenv("QWEN7"))
    args = parser.parse_args()
    if args.model is None:
        parser.error("set QWEN7 or pass --model")
    # The pilot used twice the final scratch space. Keep its original dimensions.
    with patch.multiple(gemm16, GATE_CHUNK=4736, DOWN_CHUNK=1792):
        sweep(args.model, args.kind, args.length == "long")


if __name__ == "__main__":
    main()
