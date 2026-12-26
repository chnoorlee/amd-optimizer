"""Measure Down + residual only. No graph, model loading or request scheduling."""

import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

import torch
import triton

from amd_optimizer import qwen_down9 as down


def measure(fn, repeats):
    first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    first.record()
    for _ in range(repeats):
        fn()
    last.record()
    last.synchronize()
    return first.elapsed_time(last) * 1000 / repeats


@torch.inference_mode()
def trial(m):
    def rand(rows, cols):
        return torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)

    weight = rand(3584, 18944)
    mismatches = []
    for scale in (0.125, 1., 8.):
        x = rand(m, 18944).unsqueeze(0) * scale
        r = rand(m, 3584).unsqueeze(0)

        def baseline():
            return r + torch.nn.functional.linear(x, weight)

        def custom():
            return down.down_residual(x, weight, r)

        y, z = baseline(), custom()
        mismatches.append(int((y.view(torch.int16) != z.view(torch.int16)).sum().item()))
    row = dict(length=m, mismatched_elements=mismatches, scales=[0.125, 1., 8.])
    if any(mismatches):
        return row
    for _ in range(12):
        baseline()
        custom()
    repeats = 20
    pairs = []
    order = [True, False] * 6
    random.Random(482 + m).shuffle(order)
    for custom_first in order:
        if custom_first:
            b, a = measure(custom, repeats), measure(baseline, repeats)
        else:
            a, b = measure(baseline, repeats), measure(custom, repeats)
        pairs.append(dict(custom_first=custom_first, native_us=a, candidate_us=b))
    row.update(
        repeats=repeats, pairs=pairs,
        native_us=statistics.median(p["native_us"] for p in pairs),
        candidate_us=statistics.median(p["candidate_us"] for p in pairs),
        median_gain_pct=statistics.median(
            100 * (1 - p["candidate_us"] / p["native_us"]) for p in pairs
        ),
    )
    return row


if __name__ == "__main__":
    if len(sys.argv) != 2 or Path(sys.argv[1]).exists():
        raise SystemExit("provide a new output path")
    torch.manual_seed(5203309)
    data = dict(
        source_sha256=hashlib.sha256(Path(down.__file__).read_bytes()).hexdigest(),
        torch=torch.__version__, triton=triton.__version__, device=torch.cuda.get_device_name(),
        mode="random_bf16_cuda_events", seed=5203309, graph=False,
        results=[trial(m) for m in sorted(down.SUPPORTED)],
    )
    with Path(sys.argv[1]).open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    for result in data["results"]:
        print({k: v for k, v in result.items() if k != "pairs"})
    if any(any(r["mismatched_elements"]) for r in data["results"]):
        raise SystemExit("bitwise comparison failed, see output for details")
