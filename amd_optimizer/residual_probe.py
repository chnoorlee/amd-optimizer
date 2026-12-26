"""Paired BF16 residual projections and Gate-Up weight-read throughput, no graphs."""

import argparse
import gc
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from . import qwen_gateup, qwen_residual, qwen_stream
from .bench import device_info
from .paired import summarize
from .storage import write_json

SETS = 4
CALLS = 48


def _time(fn):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(CALLS // SETS):
        for i in range(SETS):
            fn(i)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / CALLS


def _probe(kind, tile, weights, inputs, seed, pairs):
    gate = kind in ("gateup", "stream")
    if gate:
        make = qwen_gateup.make_gateup if kind == "gateup" else qwen_stream.make_stream
        ops = [make(g, u, tile=tile) for g, u in weights]
        ref = [qwen_gateup.make_gateup(g, u) for g, u in weights]
        weight_bytes = 2 * 2 * 18944 * 3584

        def baseline(i):
            return ref[i]._decode(x)

        def candidate(i):
            return ops[i]._decode(x)

    else:
        ops = [qwen_residual.make_projection(w, tile=tile) for w in weights]
        weight_bytes = 2 * weights[0].numel()

        def baseline(i):
            return r + F.linear(x, weights[i])

        def candidate(i):
            return ops[i]._decode(x, r)

    failures = torch.zeros((), dtype=torch.int64, device="cuda")
    for j, (x, r) in enumerate(inputs):
        i = j % SETS
        if gate:
            g, u = weights[i]
            expected = F.silu(F.linear(x, g)) * F.linear(x, u)
        else:
            expected = baseline(i)
        for actual in (baseline(i), candidate(i)):
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                raise RuntimeError("output metadata changed")
            neq = actual.view(torch.int16) != expected.view(torch.int16)
            failures += (neq | ~torch.isfinite(actual)).sum()
    row = dict(kind=kind, tile=tile, weight_bytes=weight_bytes, unequal=int(failures.item()))
    if row["unequal"]:
        return row
    orders = ["custom", "native"] * (pairs // 2)
    random.Random(seed).shuffle(orders)
    timings = []
    for first in orders:
        pair = dict(first=first)
        for name in (("native", "custom") if first == "native" else ("custom", "native")):
            pair[name] = _time(baseline if name == "native" else candidate)
        timings.append(pair)
    stats = summarize(timings)
    calls = sum(op.calls for op in ops)
    if calls != len(inputs) + pairs * CALLS:
        raise RuntimeError("incomplete candidate execution")
    row.update(samples=timings, timing=stats, calls=calls)
    for key in ("native", "custom"):
        # Matrix payload only. This is not a hardware DRAM transaction counter.
        row[key + "_GBps"] = weight_bytes / (stats[key + "_ms"] * 1e6)
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda", "rocm"), default="rocm")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--seed", type=int, default=1708)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output path")
    vectors, pairs = (24, 10) if args.search else (128, 20)
    report = dict(mode="residual_and_gateup", device=device_info(args.backend),
                  search=args.search, seed=args.seed, graph=False, dtype="bf16",
                  vectors=vectors, pairs=pairs, weight_sets=SETS, calls_per_sample=CALLS,
                  milliseconds_per_call=True, complete=False, cases=[])
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("graph capture forbidden")

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)

    for kind, k in (("down", 18944), ("out", 3584), ("gateup", 3584), ("stream", 3584)):
        gc.collect()
        rng = torch.Generator(device="cuda").manual_seed(args.seed)
        if kind in ("gateup", "stream"):
            weights = [(rand(18944, k) / 64, rand(18944, k) / 64) for _ in range(SETS)]
            tiles = qwen_stream._TILES if kind == "stream" else qwen_gateup._TILES[-6:]
            selected = qwen_stream._DEFAULT if kind == "stream" else qwen_gateup._TUNED
        else:
            weights = [rand(3584, k) / 64 for _ in range(SETS)]
            tiles, selected = qwen_residual._TILES, qwen_residual._DEFAULTS[k]
        inputs = [(rand(1, k), rand(1, 1, 3584)) for _ in range(vectors)]
        for tile in tiles if args.search else (selected,):
            row = _probe(kind, tile, weights, inputs, args.seed, pairs)
            stats = row.get("timing", {})
            print(kind, tile, row["unequal"], *(round(stats.get(t, 0), 5)
                  for t in ("native_ms", "custom_ms", "median_gain_pct", "ci_low_pct")))
            report["cases"].append(row)
            write_json(args.out, report)
            gc.collect()
        del inputs, weights
    report["complete"] = True
    report["exact"] = all(c["unequal"] == 0 for c in report["cases"])
    write_json(args.out, report)
    return int(not report["exact"])


if __name__ == "__main__":
    raise SystemExit(main())
