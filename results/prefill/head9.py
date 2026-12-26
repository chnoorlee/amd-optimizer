"""LM head-only paired timing. Use PYTHONPATH=. and set QWEN7 to the model directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
import time

from safetensors import safe_open
import torch
import triton

from amd_optimizer import qwen_head8 as old, qwen_head9 as new


def timed(op, x, seen, repeats):
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for _ in range(repeats):
        op._decode(x, seen)
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / repeats


@torch.inference_mode()
def run(destination):
    path = Path(os.environ["QWEN7"])
    shard = json.loads((path/"model.safetensors.index.json").read_text())
    filename = shard["weight_map"]["lm_head.weight"]
    with safe_open(path/filename, framework="pt", device="cuda:0") as f:
        weight = f.get_tensor("lm_head.weight")
    seed = 90217
    torch.manual_seed(seed)
    kwargs = dict(tile=new.TILE, exclude=(151645, 151643), history=True)
    baseline = old.make_head(weight, **kwargs)
    torch.cuda.synchronize()
    start = time.perf_counter()
    candidate = new.make_head(weight, **kwargs)
    torch.cuda.synchronize()
    setup = (time.perf_counter() - start)*1000
    bad = candidate.fallback_rows
    payload = weight.numel() * weight.element_size()
    blocks = int(bad.view(-1, new.TILE[1]).amax(-1).sum())
    result = dict(
        mode="projection_with_local_selection", card=os.environ.get("CARD"),
        checkpoint="Qwen2.5-7B-Instruct", seed=seed, inputs="random BF16 hidden states",
        graph=False, torch=torch.__version__, triton=triton.__version__, tile=new.TILE,
        gpu=torch.cuda.get_device_name(), dtype=str(weight.dtype), shape=list(weight.shape),
        source_sha256=hashlib.sha256(Path(new.__file__).read_bytes()).hexdigest(),
        original_bytes=payload, additional_bytes=candidate.packed_bytes, setup_wall_ms=setup,
        fallback_rows=int(bad.sum()), fallback_tiles=blocks, checks=[], samples=[],
        repeats=20, complete=False,
    )
    for i in range(32):
        x = torch.randn((1, 1, 3584), device="cuda", dtype=torch.bfloat16) * 2**(i%9-4)
        ids = torch.randint(152064, (1, (52, 64, 2033, 3829)[i%4]), device="cuda")
        seen = torch.zeros((1, 152064), device="cuda", dtype=torch.bool).scatter_(1, ids, True)
        ref = torch.nn.functional.linear(x, weight)
        scores = ref[:, 0].float()
        scores = torch.where(seen, torch.where(scores < 0, scores*1.05, scores/1.05), scores)
        scores[:, list(kwargs["exclude"])] = -float("inf")
        winner = scores.argmax(-1)
        y, p = baseline(x, seen)
        z, q = candidate(x, seen)
        counts = [int((v.view(torch.int16) != ref.view(torch.int16)).sum()) for v in (y, z)]
        match = torch.equal(p, q) and torch.equal(candidate.finish(q, scores, ids), winner)
        if any(counts) or not match:
            raise RuntimeError((i, counts, match))
        result["checks"].append(dict(mismatches=counts, selection_equal=match))
    ops = dict(v8=baseline, v9=candidate)
    for op in ops.values():
        timed(op, x, seen, 100)
    orders = ["v8", "v9"]*20
    random.Random(seed).shuffle(orders)
    samples = result["samples"]
    for first in orders:
        row = dict(first=first)
        for key in sorted(ops, key=lambda k: k != first):
            row[key] = timed(ops[key], x, seen, result["repeats"])
        samples.append(row)
    for key in ops:
        us = median(r[key] for r in samples)
        result[key] = dict(median_us=us, logical_weight_GB_s=payload/us/1e3)
    result["median_gain_pct"] = median(100*(1-r["v9"]/r["v8"]) for r in samples)
    result["wins"] = sum(r["v9"] < r["v8"] for r in samples)
    result["complete"] = True
    print({k:v for k,v in result.items() if k not in ("samples","checks")})
    with destination.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    destination = parser.parse_args().output
    if destination.exists():
        parser.error("provide a new output path")
    run(destination)
