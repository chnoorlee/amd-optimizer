"""Qwen layer zero, synthetic inputs, bit checks and balanced CUDA-event timings."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
from statistics import median

import torch
from safetensors import safe_open
from torch.nn import functional as F
import triton

from amd_optimizer import (attention13, attention14, decode14, gemm12, gemm13,
                           gemm14, layout13, qwen_down9, single11)
from amd_optimizer.storage import write_json
from results.direct12 import micro as prior

SEED = prior.SEED
WARMUP = 12


def config(m, params):
    a, b, warps, stages = params
    return dict(tokens_per_cta=a, projected_cols_per_cta=b, warps=warps, stages=stages,
                m_tiles_per_weight_block=(m + a - 1) // a)


def resources(kernel, fn):
    # Each (M, N, operation) is visited once. Fail if a cached specialization
    # from a different launch would make attribution ambiguous.
    cache = kernel.device_caches[torch.cuda.current_device()][0]
    prior_keys = set(cache)
    fn()
    key, = set(cache) - prior_keys
    compiled = cache[key]
    return dict(n_regs=compiled.n_regs, n_spills=compiled.n_spills,
                shared=compiled.metadata.shared, mma_sync=compiled.asm["ptx"].count("mma.sync"))


def attention_weights(root, hashes):
    index = root / "model.safetensors.index.json"
    mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"] if index.exists() else {}

    def read(kind, field):
        key = f"model.layers.0.self_attn.{kind}_proj.{field}"
        shard = mapping[key] if mapping else "model.safetensors"
        if Path(shard).name != shard:
            raise ValueError("expected a shard filename")
        with safe_open(root / shard, framework="pt", device="cpu") as f:
            w = f.get_tensor(key)
            hashes[key] = hashlib.sha256(w.view(torch.uint8).numpy()).hexdigest()
            return w.cuda()

    return {k: (read(k, "weight"), None if k == "o" else read(k, "bias")) for k in "qkvo"}


def as_tuple(out):
    return out if isinstance(out, tuple) else (out,)


def measure(m, kind, reference, methods, kernels, tiles, new):
    stats = {name: resources(kernel, methods[name]) for name, kernel in kernels.items()}
    errors = {}
    for name, fn in methods.items():
        errors[name] = 0
        for y, target in zip(as_tuple(fn()), as_tuple(reference), strict=True):
            if y.shape != target.shape or y.dtype != target.dtype:
                raise ValueError(f"{name} output shape or dtype mismatch")
            errors[name] += int((y.view(torch.int16) != target.view(torch.int16)).sum().item())
    if any(errors.values()):
        raise ArithmeticError(f"{m} {kind} BF16 bit mismatches {errors}")

    for _ in range(WARMUP):
        for fn in methods.values():
            fn()
    orders = list(itertools.permutations(methods))
    orders *= 24 // len(orders)
    random.Random(SEED + m).shuffle(orders)
    samples = [dict(order=order, us={k: prior.elapsed_us(methods[k]) for k in order})
               for order in orders]
    medians = {k: median(s["us"][k] for s in samples) for k in methods}
    gains = {k: median(100 * (1 - s["us"]["v14"] / s["us"][k]) for s in samples)
             for k in methods if k != "v14"}
    print(m, kind, medians, gains, flush=True)
    return dict(length=m, op=kind, side_rows=new.side_rows, packed_bytes=new.packed_bytes,
                bit_mismatches=errors, tiles=tiles, resources=stats, median_us=medians,
                v14_paired_reduction_pct=gains, samples=samples)


def mlp_trial(m, kind, projections, tensors):
    x = torch.randn(1, m, projections["v14"].shape[1], dtype=torch.bfloat16, device="cuda")
    modules = {"v12": gemm12, "v13": gemm13, "v14": gemm14}
    gate = kind == "gate"
    if gate:
        reference = F.silu(F.linear(x, tensors["gate"])) * F.linear(x, tensors["up"])
        methods = {k: lambda k=k: modules[k].gate_up(x, projections[k]) for k in modules}
    else:
        r = torch.randn(1, m, 3584, dtype=x.dtype, device=x.device)
        reference = r + F.linear(x, tensors["down"])
        methods = {k: lambda k=k: modules[k].down_residual(x, projections[k], r) for k in modules}
    kernels = {k: mod.kernels()[0 if gate else 1] for k, mod in modules.items()}
    tiles = {k: config(m, (mod.GATE if gate else mod.DOWN)[m == 2033]) for k, mod in modules.items()}
    return measure(m, kind, reference, methods, kernels, tiles, projections["v14"])


def attention_trial(m, kind, tensors, old, new):
    x = torch.randn(1, m, 3584, dtype=torch.bfloat16, device="cuda")

    def native():
        if kind == "o":
            return F.linear(x, *tensors["o"])
        return tuple(F.linear(x, *tensors[slot]) for slot in "qkv")

    methods = {"v12": native, "v13": lambda: old.prefill(x), "v14": lambda: new.prefill(x)}
    tiles = {"v14": config(m, attention14.TILES[m == 2033])}
    case = measure(m, kind, native(), methods, {"v14": attention14.kernel()}, tiles, new)
    if not old.restores or new.restores or not new.gemm_calls:
        raise RuntimeError("unexpected attention path")
    return case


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
        ops = {k: mod.Projection(kind, *weights) for k, mod in
               (("v12", single11), ("v13", layout13), ("v14", decode14))}
        for op in ops.values():
            if op.packed_bytes != ops["v12"].packed_bytes:
                raise ArithmeticError("unexpected MLP size change")
            for i, slot in enumerate(slots):
                if not torch.equal(op.materialize(i).view(torch.int16), weights[i].view(torch.int16)):
                    raise ArithmeticError(f"weight round trip failed for {slot}")
        cases.extend(mlp_trial(m, kind, ops, tensors) for m in (52, 64, 2033))

    attn = attention_weights(args.model, hashes)
    for kind in ("qkv", "o"):
        params = tuple(attn[k][0] for k in kind), tuple(attn[k][1] for k in kind if k != "o")
        old, new = attention13._Projection(*params), attention14._Projection(*params)
        if old.packed_bytes != new.packed_bytes:
            raise ArithmeticError("unexpected attention size change")
        cases.extend(attention_trial(m, kind, attn, old, new) for m in (52, 64, 2033))

    paths = [Path(__file__)] + [Path(mod.__file__) for mod in
                                (prior, gemm12, gemm13, gemm14, layout13, single11,
                                 qwen_down9, decode14, attention13, attention14)]
    sources = {f"{p.parent.name}/{p.name}": hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}
    visible = hashlib.sha256(os.getenv("CUDA_VISIBLE_DEVICES", "").encode()).hexdigest()
    write_json(args.out, dict(mode="layer0_bf16_randn_cuda_events", graph=False, visible=visible, seed=SEED,
                              warmup=WARMUP, repeats=prior.REPEATS, card=os.getenv("CARD"),
                              torch=torch.__version__, triton=triton.__version__,
                              device=torch.cuda.get_device_name(), sources=sources,
                              weights_sha256=hashes, cases=cases))


if __name__ == "__main__":
    main()
