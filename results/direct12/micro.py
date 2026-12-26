"""Layer-zero BF16 weights, synthetic activations and balanced CUDA-event timings."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import re
from statistics import median

import torch
from safetensors import safe_open
from torch.nn import functional as F
import triton

from amd_optimizer import gemm12, long_down11, long_gate11, qwen_prefill9, single11
from amd_optimizer.storage import write_json

SEED = 1203312
REPEATS = 8


def weights(root):
    index = root / "model.safetensors.index.json"
    mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"] if index.exists() else {}
    tensors, hashes = {}, {}
    for name in ("gate", "up", "down"):
        key = f"model.layers.0.mlp.{name}_proj.weight"
        shard = mapping[key] if mapping else "model.safetensors"
        if Path(shard).name != shard:
            raise ValueError("expected a shard filename")
        with safe_open(root / shard, framework="pt", device="cpu") as f:
            w = f.get_tensor(key)
            hashes[key] = hashlib.sha256(w.view(torch.uint8).numpy()).hexdigest()
            tensors[name] = w.cuda()
    return tensors, hashes


def elapsed_us(fn):
    first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    first.record()
    for _ in range(REPEATS):
        fn()
    last.record()
    last.synchronize()
    return first.elapsed_time(last) * 1000 / REPEATS


def compiled(kind):
    # Triton 3.4 maintains a separate cache for each JIT function and device.
    if not triton.__version__.startswith("3.4."):
        return {}
    kernel = gemm12.kernels()[0 if kind == "gate" else 1]
    return kernel.device_caches[torch.cuda.current_device()][0]


def trial(m, op, tensors):
    def rand(k):
        return torch.randn(1, m, k, dtype=torch.bfloat16, device="cuda")

    x = rand(op.shape[1])
    if op.kind == "gate":
        gate, up = tensors["gate"], tensors["up"]
        reference = F.silu(F.linear(x, gate)) * F.linear(x, up)
        run = long_gate11.gate_up if m == 2033 else qwen_prefill9.gate_up
        methods = {
            "dense": lambda: run(x, gate, up),
            "single": lambda: run(x, op.materialize(), op.materialize(1)),
            "direct": lambda: gemm12.gate_up(x, op),
        }
    else:
        residual, down = rand(3584), tensors["down"]
        reference = residual + F.linear(x, down)

        def project(w):
            # Match plan11._Prefill, including its native short-prompt Down.
            if m == 2033:
                return long_down11.down_residual(x, w, residual)
            return residual + F.linear(x, w)

        methods = {
            "dense": lambda: project(down),
            "single": lambda: project(op.materialize()),
            "direct": lambda: gemm12.down_residual(x, op, residual),
        }

    before = set(compiled(op.kind))
    errors = {}
    for name, fn in methods.items():
        y = fn()
        if y.shape != reference.shape or y.dtype != reference.dtype:
            raise ValueError(f"{name} output shape or dtype mismatch")
        errors[name] = int((y.view(torch.int16) != reference.view(torch.int16)).sum().item())
    if any(errors.values()):
        raise ArithmeticError(f"{m} {op.kind} BF16 bit mismatches {errors}")
    cache = compiled(op.kind)
    info = None
    if triton.__version__.startswith("3.4."):
        key, = set(cache) - before
        ck = cache[key]
        info = dict(n_regs=ck.n_regs, n_spills=ck.n_spills, shared_bytes=ck.metadata.shared,
                    mma_k_widths=sorted({int(k) for k in re.findall(r"kWidth = (\d+)", ck.asm["ttgir"])}))

    for _ in range(12):
        for fn in methods.values():
            fn()
    orders = list(itertools.permutations(methods)) * 4
    random.Random(SEED + m).shuffle(orders)
    samples = [dict(order=order, us={k: elapsed_us(methods[k]) for k in order}) for order in orders]
    medians = {k: median(s["us"][k] for s in samples) for k in methods}
    gains = {k: median(100 * (1 - s["us"]["direct"] / s["us"][k]) for s in samples)
             for k in ("single", "dense")}
    print(m, op.kind, medians, gains, info, flush=True)
    return dict(length=m, op=op.kind, side_rows=op.side_rows, packed_bytes=op.packed_bytes,
                bit_mismatches=errors, direct_gemm=info, median_us=medians,
                paired_reduction_pct=gains, samples=samples)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    torch.manual_seed(SEED)
    tensors, hashes = weights(args.model)
    cases = []
    for kind, slots in (("gate", ("gate", "up")), ("down", ("down",))):
        op = single11.Projection(kind, *(tensors[s] for s in slots))
        for i, slot in enumerate(slots):
            if not torch.equal(op.materialize(i).view(torch.int16), tensors[slot].view(torch.int16)):
                raise ArithmeticError(f"weight round trip failed for {slot}")
        cases.extend(trial(m, op, tensors) for m in (52, 64, 2033))

    paths = [Path(__file__)] + [Path(mod.__file__) for mod in
                                (gemm12, long_down11, long_gate11, qwen_prefill9, single11)]
    sources = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}
    write_json(args.out, dict(mode="layer0_bf16_randn_cuda_events", graph=False, seed=SEED,
                              repeats=REPEATS, card=os.getenv("CARD"), torch=torch.__version__,
                              triton=triton.__version__, device=torch.cuda.get_device_name(),
                              sources=sources, weights_sha256=hashes, cases=cases))


if __name__ == "__main__":
    main()
