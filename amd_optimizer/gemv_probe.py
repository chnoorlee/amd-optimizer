"""Reproduce isolated BF16 GEMV and fused QKV tests on synthetic data."""

import argparse
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .bench import device_info
from .paired import summarize
from .qwen_gemv import _TILES, make_gemv
from .qwen_qkv import _SHAPES, make_qkv
from .storage import write_json

SETS = 8
REPEATS = 128
PAIRS = 20


def _measure(fn):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for _ in range(REPEATS // SETS):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / (REPEATS * 1e6)


def _probe(shape, seed):
    qkv = shape is None
    shapes = _SHAPES if qkv else (shape,)
    k = shapes[0][1]
    count = 512 if qkv else 128
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def rand(size):
        return torch.randn(size, dtype=torch.bfloat16, device="cuda", generator=rng)

    weights = [tuple(rand(s) for s in shapes) for _ in range(SETS)]
    ops = [(make_qkv if qkv else make_gemv)(*w) for w in weights]
    decoders = [op._decode for op in ops]
    failures = torch.zeros((), dtype=torch.int64, device="cuda")
    for i in range(count):
        x = rand((1, k))
        w = weights[i % SETS]
        y = decoders[i % SETS](x)
        outputs = y if qkv else (y,)
        if len(outputs) != (3 if qkv else 1):
            raise RuntimeError("missing GEMV outputs")
        for j, actual in enumerate(outputs):
            ref = F.linear(x, w[j], w[j + 3] if qkv else None)
            if ref.shape != actual.shape or ref.dtype != actual.dtype:
                raise RuntimeError("incorrect output metadata")
            diff = actual.view(torch.int16) != ref.view(torch.int16)
            failures += (diff | ~torch.isfinite(actual)).sum()
    name = "qkv" if qkv else f"{shape[0]}x{shape[1]}"
    row = dict(
        name=name,
        weight_shapes=shapes,
        seed=seed,
        vectors=count,
        values=count * (4608 if qkv else shape[0]),
        unequal_or_nonfinite=int(failures.item()),
    )
    if row["unequal_or_nonfinite"]:
        return row

    # Operands are allocated before measurement. Loop over eight independent
    # weight sets to reduce repeated accesses to the same cached matrix.
    def native():
        if qkv:
            for q, key, v, qb, kb, vb in weights:
                F.linear(x, q, qb), F.linear(x, key, kb), F.linear(x, v, vb)
        else:
            for (weight,) in weights:
                F.linear(x, weight)

    def custom():
        for decode in decoders:
            decode(x)

    orders = ["native", "custom"] * (PAIRS // 2)
    random.Random(seed).shuffle(orders)
    samples = []
    for first in orders:
        pair = dict(first=first)
        for key in (("native", "custom") if first == "native" else ("custom", "native")):
            pair[key] = _measure(native if key == "native" else custom)
        samples.append(pair)
    calls = sum(op.calls for op in ops)
    if calls != count + PAIRS * REPEATS:
        raise RuntimeError("unexpected GEMV invocation count")
    row.update(samples=samples, timing=summarize(samples), calls=calls)
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda", "rocm"), default="rocm")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output path")
    report = dict(
        mode="synthetic_decode_gemv",
        device=device_info(args.backend),
        graph=False,
        precision="bf16",
        weight_sets=SETS,
        calls_per_sample=REPEATS,
        pairs=PAIRS,
        milliseconds_per_call=True,
        complete=False,
        cases=[],
    )
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("graph capture forbidden")
    for shape in [*_TILES, None]:
        case = _probe(shape, 370 if shape is None else 987)
        print(case["name"], case["unequal_or_nonfinite"], case.get("timing"), flush=True)
        report["cases"].append(case)
        write_json(args.out, report)
    exact = all(c["unequal_or_nonfinite"] == 0 for c in report["cases"])
    report.update(complete=True, exact=exact)
    write_json(args.out, report)
    return int(not exact)


if __name__ == "__main__":
    raise SystemExit(main())
