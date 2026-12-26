"""Select decode layouts on one real layer, separately from whole-model validation."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import median

import torch

from amd_optimizer import packed_mlp, qwen, qwen_gateup, qwen_residual

TILES = {
    "gate": [(1, 1, 8), (2, 2, 8), (4, 4, 8), (1, 1, 16), (2, 2, 16)],
    "down": [(1, 1, 8), (2, 2, 8), (2, 2, 16), (4, 4, 8), (1, 1, 16)],
    "out": [(2, 1, 8), (8, 4, 8), (4, 2, 16), (4, 2, 8)],
}


def measure(op, inputs):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(50):
        op._decode(*inputs)
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / 50


@torch.inference_mode()
def trial(layer, kind):
    gate = kind == "gate"
    if gate:
        weights = layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight
        reference = qwen_gateup.make_gateup(*weights)
        packed = packed_mlp.make_gateup(*weights)
    else:
        w = layer.mlp.down_proj.weight if kind == "down" else layer.self_attn.o_proj.weight
        reference = qwen_residual.make_projection(w)
        packed = packed_mlp.make_projection(w)
    candidates = {str(t): packed.with_tile(t) for t in TILES[kind]}
    for scale in (0.125, 1., 8.):
        def rand(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * scale

        inputs = (rand(1, 3584),) if gate else (rand(1, w.size(1)), rand(1, 1, 3584))
        expected = reference(*inputs).view(torch.int16)
        for tile, op in candidates.items():
            if not torch.equal(op(*inputs).view(torch.int16), expected):
                raise RuntimeError(f"rounding mismatch {kind} {tile} {scale}")
    candidates["original"] = reference
    for op in candidates.values():
        measure(op, inputs)
    timings = []
    rng = random.Random(325)
    keys = list(candidates)
    for _ in range(10):
        rng.shuffle(keys)
        timings.append({k: measure(candidates[k], inputs) for k in keys})
    us = {key: median(t[key] for t in timings) for key in keys}
    print(kind, us, flush=True)
    return dict(kind=kind, median_us=us, timings_us=timings, repeats=50, mismatches=0,
                packed_bytes=packed.packed_bytes, fallback_rows=int(packed.fallback_rows.sum()))


def run(loaded, out):
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(94210)
    model, _, device, metadata, _ = loaded
    data = dict(model=metadata, device=device, layer=12, graph=False, seed=94210,
                source_sha256=hashlib.sha256(Path(packed_mlp.__file__).read_bytes()).hexdigest(),
                results=[trial(model.model.layers[12], kind) for kind in TILES])
    with out.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=["cuda", "rocm"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    with torch.inference_mode():
        run(qwen.load_model(args), args.out)
