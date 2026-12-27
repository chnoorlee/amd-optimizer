"""Compare load pipeline depth and warp count in the long v14 MLP kernels reused by v15."""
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
from triton.runtime.errors import OutOfResources

from amd_optimizer import decode14, gemm14
from amd_optimizer.storage import write_json
from results.register14 import micro

M = 2033
SEED = 1512033
OPTIONS = {"production": (4, 1), "pipeline": (4, 2),
           "more_warps": (8, 1), "both": (8, 2)}


def trial(kind, tensors):
    gate = kind == "gate"
    a, b, warps, stages = gemm14.GATE[True] if gate else gemm14.DOWN[True]
    if (warps, stages) != OPTIONS["production"]:
        raise RuntimeError("production configuration changed")
    slots = ("gate", "up") if gate else ("down",)
    op = decode14.Projection(kind, *(tensors[k] for k in slots))
    x = torch.randn((1, M, op.shape[1]), device="cuda", dtype=torch.bfloat16)
    if gate:
        ref = F.silu(F.linear(x, tensors["gate"])) * F.linear(x, tensors["up"])
        extra = ()
    else:
        residual = x.new_empty(1, M, 3584).normal_()
        ref = residual + F.linear(x, tensors["down"])
        extra = (residual,)
    y = torch.empty_like(ref)
    kernel = gemm14.kernels()[0 if gate else 1]
    blocks = triton.cdiv(M, a) * (ref.shape[-1] // b)
    grid = (blocks,) if gate else (blocks, 1)
    args = (x, *op.args, *extra, y, M, a, b)

    def launch(key):
        warps, stages = OPTIONS[key]
        return kernel[grid](*args, num_warps=warps, num_stages=stages, enable_fp_fusion=not gate)

    stats, rejected = {}, {}
    for name in OPTIONS:
        y.fill_(torch.nan)
        try:
            compiled = launch(name)
        except OutOfResources as exc:
            if name == "production" or exc.name != "shared memory":
                raise
            rejected[name] = dict(shared_bytes=exc.required, limit_bytes=exc.limit)
            continue
        errors = int(torch.count_nonzero(y.view(torch.int16) != ref.view(torch.int16)).item())
        if errors:
            raise ArithmeticError(f"{kind} {name} mismatched BF16 values {errors}")
        stats[name] = dict(n_regs=compiled.n_regs, n_spills=compiled.n_spills,
                           shared=compiled.metadata.shared, bit_mismatches=errors)
        for _ in range(micro.WARMUP):
            launch(name)
    orders = list(itertools.permutations(stats))
    orders *= 24 // len(orders)
    random.Random(SEED).shuffle(orders)
    samples = []
    for order in orders:
        times = {k: micro.prior.elapsed_us(lambda k=k: launch(k)) for k in order}
        samples.append(dict(order=order, us=times))
    for key in stats:
        stats[key]["median_us"] = median(s["us"][key] for s in samples)
    print(kind, stats, flush=True)
    return dict(op=kind, tile=(a, b), stats=stats, rejected=rejected, samples=samples)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    torch.manual_seed(SEED)
    tensors, hashes = micro.prior.weights(args.model)
    paths = [Path(__file__), *(Path(mod.__file__) for mod in
                            (micro, micro.prior, decode14, gemm14))]
    sources = {f"{p.parent.name}/{p.name}": hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}
    visible = hashlib.sha256(os.getenv("CUDA_VISIBLE_DEVICES", "").encode()).hexdigest()
    cases = [trial(kind, tensors) for kind in ("gate", "down")]
    write_json(args.out, dict(mode="mlp_pipeline_sweep", length=M, graph=False, seed=SEED,
                              warmup=micro.WARMUP, repeats=micro.prior.REPEATS,
                              card=os.getenv("CARD"), visible=visible, options=OPTIONS,
                              torch=torch.__version__, triton=triton.__version__,
                              device=torch.cuda.get_device_name(), sources=sources,
                              weights_sha256=hashes, cases=cases))


if __name__ == "__main__":
    main()
