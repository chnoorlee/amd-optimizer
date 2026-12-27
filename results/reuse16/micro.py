"""Time complete MLP calls, including each temporary allocation and unpack."""
import argparse
from contextlib import nullcontext
from functools import partial
import hashlib
import itertools
import os
from pathlib import Path
import random
from statistics import median
from unittest.mock import patch

import torch
from torch.nn import functional as F
import triton

from amd_optimizer import decode14, gemm12, gemm14, gemm16, qwen_down9, single11
from amd_optimizer.storage import write_json
from results.register14 import micro as shared


def trials(kind, tensors):
    gate = kind == "gate"
    weights = [tensors[k] for k in (("gate", "up") if gate else ("down",))]
    old, new = (mod.Projection(kind, *weights) for mod in (single11, decode14))
    for op in (old, new):
        if op.packed_bytes != old.packed_bytes or op.side_rows != old.side_rows:
            raise ValueError("different packed sizes or exception tables")
        for i, weight in enumerate(weights):
            if not torch.equal(op.materialize(i).view(torch.int16), weight.view(torch.int16)):
                raise ArithmeticError(f"{kind} weight round trip failed")
    return [measure(kind, m, weights, old, new) for m in (52, 64, 2033)]


def measure(kind, m, weights, old, new):
    gate = kind == "gate"
    long = m == 2033
    x = torch.randn(1, m, new.shape[1], dtype=torch.bfloat16, device="cuda")
    if gate:
        ref = F.silu(F.linear(x, weights[0])) * F.linear(x, weights[1])
        extra = ()
    else:
        r = x.new_empty(1, m, 3584).normal_()
        ref = r + F.linear(x, weights[0])
        extra = (r,)

    param = kind.upper()
    kernel_idx = 0 if gate else 1
    active = getattr(gemm16, param if long else "SHORT_" + param)
    tiles = {name: shared.config(m, getattr(mod, param)[long])
             for name, mod in (("v12", gemm12), ("v15", gemm14))}
    staging = dict(unpack_calls=0, scratch_bytes=0)
    alternate = None
    if long:
        if active[-1] not in (2, 3):
            raise ValueError("expected two or three pipeline stages")
        alternate = (*active[:-1], 5 - active[-1])
        tiles["alternate"] = shared.config(m, alternate)
        chunk = gemm16.GATE_CHUNK if gate else gemm16.DOWN_CHUNK
        scratch = x.new_empty(len(weights) * chunk, new.shape[1])
        stage = shared.resources(gemm16.kernels()[0], partial(gemm16._stage, new, scratch, 0))
        staging = dict(chunk_rows=chunk, scratch_bytes=scratch.nbytes,
                       unpack_calls=new.shape[0] // chunk, stage_resources=stage)
        del scratch
    tiles["v16"] = shared.config(m, active)

    def setting(key):
        # Set the alternative depth outside the timed loop and restore it on errors.
        return patch.object(gemm16, param, alternate) if key == "alternate" else nullcontext()

    methods, stats, errors = {}, {}, {}
    for key in tiles:
        mod = {"v12": gemm12, "v15": gemm14}.get(key, gemm16)
        op = old if key == "v12" else new
        fn = mod.gate_up if gate else mod.down_residual
        methods[key] = partial(fn, x, op, *extra)
        owner = gemm14 if mod is gemm16 and not long else mod
        kernel = owner.kernels()[kernel_idx + int(owner is gemm16)]
        with setting(key):
            stats[key] = shared.resources(kernel, methods[key])
            y = methods[key]()
            if y.shape != ref.shape or y.dtype != ref.dtype:
                raise ValueError("output shape or dtype mismatch")
            errors[key] = (y.view(torch.int16) != ref.view(torch.int16)).count_nonzero().item()
            if errors[key]:
                raise ArithmeticError(f"{kind} {key} BF16 bit mismatches {errors[key]}")
            del y
            for _ in range(shared.WARMUP):
                methods[key]()
    orders = list(itertools.permutations(methods))
    orders *= 24 // len(orders)
    random.Random(shared.prior.SEED + m).shuffle(orders)
    samples = []
    for order in orders:
        times = {}
        for key in order:
            with setting(key):
                times[key] = shared.prior.elapsed_us(methods[key])
        samples.append(dict(order=order, us=times))
    medians = {k: median(s["us"][k] for s in samples) for k in methods}
    gains = {k: median(100 * (1 - s["us"]["v16"] / s["us"][k]) for s in samples)
             for k in methods if k != "v16"}
    print(kind, m, medians, gains, flush=True)
    return dict(op=kind, length=m, side_rows=new.side_rows, packed_bytes=new.packed_bytes,
                resources=stats, bit_mismatches=errors, tiles=tiles, samples=samples,
                median_us=medians, v16_paired_reduction_pct=gains, **staging)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    torch.manual_seed(shared.prior.SEED)
    tensors, hashes = shared.prior.weights(args.model)
    paths = [Path(__file__), *(Path(mod.__file__) for mod in
             (shared.prior, shared, gemm12, gemm14, gemm16, single11, qwen_down9, decode14))]
    sources = {f"{p.parent.name}/{p.name}": hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}
    visible = hashlib.sha256(os.getenv("CUDA_VISIBLE_DEVICES", "").encode()).hexdigest()
    cases = [case for kind in ("gate", "down") for case in trials(kind, tensors)]
    write_json(args.out, dict(mode="layer0_bf16_randn_cuda_events", graph=False, visible=visible,
                              seed=shared.prior.SEED, warmup=shared.WARMUP, repeats=shared.prior.REPEATS,
                              card=os.getenv("CARD"), torch=torch.__version__, triton=triton.__version__,
                              device=torch.cuda.get_device_name(), sources=sources,
                              weights_sha256=hashes, cases=cases))


if __name__ == "__main__":
    main()
