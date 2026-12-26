"""Compare ordered Gate-Up tiles to two native GEMVs with the v5 SwiGLU kernel."""

import argparse
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .bench import device_info
from .paired import summarize
from .qwen_gateup import _DEFAULT, _TILES, make_gateup
from .qwen_swiglu import make_swiglu
from .storage import write_json

SETS = 4
VECTORS = 128
REPEATS = 48
PAIRS = 20
SEED = 637


def _measure(fn):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for _ in range(REPEATS // SETS):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / (REPEATS * 1e6)


def _probe(tile, inputs, weights):
    ops = [make_gateup(g, u, tile=tile) for g, u in weights]
    decoders = [op._decode for op in ops]
    swiglu = make_swiglu()
    activate = swiglu._decode_inplace
    failed = torch.zeros((), dtype=torch.int64, device="cuda")
    for i, x in enumerate(inputs):
        g, u = weights[i % SETS]
        a, b = F.linear(x, g), F.linear(x, u)
        expected = F.silu(a) * b
        baseline = activate(a, b)
        result = decoders[i % SETS](x)
        for value in (baseline, result):
            if value.shape != expected.shape or value.dtype != expected.dtype:
                raise RuntimeError("incorrect output shape or dtype")
            unequal = value.view(torch.int16) != expected.view(torch.int16)
            failed += (unequal | ~torch.isfinite(value)).sum()
    row = dict(tile=tile, selected=tile == _DEFAULT, unequal_or_nonfinite=int(failed.item()))
    if row["unequal_or_nonfinite"]:
        return row

    # Reuse one activation for timing, rotating all four pairs of weights.
    x = inputs[-1]

    def native():
        for g, u in weights:
            activate(F.linear(x, g), F.linear(x, u))

    def custom():
        for decode in decoders:
            decode(x)

    orders = ["native", "custom"] * (PAIRS // 2)
    random.Random(SEED).shuffle(orders)
    samples = []
    for first in orders:
        pair = dict(first=first)
        for key in (("native", "custom") if first == "native" else ("custom", "native")):
            pair[key] = _measure(native if key == "native" else custom)
        samples.append(pair)
    calls = sum(op.calls for op in ops)
    if calls != VECTORS + PAIRS * REPEATS or calls != swiglu.calls:
        raise RuntimeError("unexpected Gate-Up or v5 SwiGLU launch count")
    row.update(samples=samples, timing=summarize(samples), calls_per_path=calls)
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
        mode="synthetic_decode_gateup",
        device=device_info(args.backend),
        graph=False,
        precision="bf16",
        native="F.linear x2 + v5 _decode_inplace",
        reference="F.silu(F.linear(x, gate)) * F.linear(x, up)",
        weight_sets=SETS,
        weight_shape=[18944, 3584],
        input_shape=[1, 3584],
        validation_vectors=VECTORS,
        validation_values_per_path=VECTORS * 18944,
        seed=SEED,
        calls_per_sample=REPEATS,
        pairs=PAIRS,
        milliseconds_per_call=True,
        tile_fields=["rows", "warps", "unroll"],
        complete=False,
        cases=[],
    )
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("graph capture forbidden")
    rng = torch.Generator(device="cuda").manual_seed(SEED)

    def rand(rows):
        return torch.randn((rows, 3584), dtype=torch.bfloat16, device="cuda", generator=rng)

    weights = [(rand(18944) / 64, rand(18944) / 64) for _ in range(SETS)]
    inputs = [rand(1) for _ in range(VECTORS)]
    for tile in _TILES:
        case = _probe(tile, inputs, weights)
        print(tile, case["unequal_or_nonfinite"], case.get("timing"), flush=True)
        report["cases"].append(case)
        write_json(args.out, report)
    exact = all(c["unequal_or_nonfinite"] == 0 for c in report["cases"])
    report.update(complete=True, exact=exact)
    write_json(args.out, report)
    return int(not exact)


if __name__ == "__main__":
    raise SystemExit(main())
