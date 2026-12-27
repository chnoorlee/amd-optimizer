"""Compare load pipeline depth and warp count in the same v15 long attention GEMM."""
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

from amd_optimizer import attention15
from amd_optimizer.storage import write_json
from results.register14 import micro

TILES = {"production": (128, 64, 4, 1), "pipeline": (128, 64, 4, 2),
         "more_warps": (128, 64, 8, 1), "both": (128, 64, 8, 2)}
M = 2033
SEED = 1502033


def trial(kind, tensors):
    x = torch.randn((1, M, 3584), device="cuda", dtype=torch.bfloat16)
    weights = tuple(tensors[key][0] for key in kind)
    biases = tuple(tensors[key][1] for key in kind if key != "o")
    op = attention15._Projection(weights, biases)
    ref = tuple(F.linear(x, *tensors[k]) for k in kind)
    y = tuple(torch.full_like(r, torch.nan) for r in ref)
    out = y if biases else y * 3
    w, p, signs, side = op.args
    kernel = attention15.kernel()
    args = (x, w, p, signs.view(torch.uint16), side, *(biases or out), *out, M, op.n)

    has = bool(op.side_rows)
    grid, *_ = attention15.config(M, op.n, has)

    def launch(key):
        a, b, warps, stages = TILES[key]
        return kernel[grid](*args, a, b, has, num_warps=warps, num_stages=stages,
                            enable_fp_fusion=False)

    stats = {}
    for name in TILES:
        for r in y:
            r.fill_(torch.nan)
        compiled = launch(name)
        errors = [int(torch.count_nonzero(r.view(torch.int16) != t.view(torch.int16)).item())
                  for r, t in zip(y, ref, strict=True)]
        if any(errors):
            raise ArithmeticError(f"{kind} {name} mismatched BF16 values {errors}")
        stats[name] = dict(n_regs=compiled.n_regs, n_spills=compiled.n_spills,
                           shared=compiled.metadata.shared, bit_mismatches=errors)
        for _ in range(micro.WARMUP):
            launch(name)
    orders = list(itertools.permutations(TILES))
    random.Random(SEED).shuffle(orders)
    samples = []
    for order in orders:
        times = {k: micro.prior.elapsed_us(lambda k=k: launch(k)) for k in order}
        samples.append(dict(order=order, us=times))
    for key in TILES:
        stats[key]["median_us"] = median(s["us"][key] for s in samples)
    print(kind, stats, flush=True)
    return dict(op=kind, stats=stats, samples=samples)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    if attention15.TILES[True] != TILES["production"]:
        raise RuntimeError("production configuration changed")
    torch.manual_seed(SEED)
    hashes = {}
    tensors = micro.attention_weights(args.model, hashes)
    paths = [Path(__file__), *(Path(mod.__file__) for mod in
                            (micro, micro.prior, micro.attention13, attention15))]
    sources = {f"{p.parent.name}/{p.name}": hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}
    visible = hashlib.sha256(os.getenv("CUDA_VISIBLE_DEVICES", "").encode()).hexdigest()
    cases = [trial(kind, tensors) for kind in ("qkv", "o")]
    write_json(args.out, dict(mode="attention_pipeline_sweep", length=M, graph=False, seed=SEED,
                              warmup=micro.WARMUP, repeats=micro.prior.REPEATS,
                              card=os.getenv("CARD"), visible=visible, tiles=TILES,
                              torch=torch.__version__, triton=triton.__version__,
                              device=torch.cuda.get_device_name(), sources=sources,
                              weights_sha256=hashes, cases=cases))


if __name__ == "__main__":
    main()
