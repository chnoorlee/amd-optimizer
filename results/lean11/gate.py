"""Paired BF16 GPU-event test of a long-prompt Gate-Up + SwiGLU candidate."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import sys

import torch
import triton

from amd_optimizer import long_gate11, qwen_prefill9
from amd_optimizer.qwen_swiglu import make_swiglu

SEED = 1203311
REPEATS = 16


def measure(fn):
    first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    first.record()
    for _ in range(REPEATS):
        fn()
    last.record()
    last.synchronize()
    return first.elapsed_time(last) * 1000 / REPEATS


@torch.inference_mode()
def trial():
    def rand(rows, cols):
        return torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)

    gate, up = rand(18944, 3584), rand(18944, 3584)
    swi = make_swiglu()
    methods = {
        "reference": lambda: swi(x @ gate.T, x @ up.T),
        "previous": lambda: qwen_prefill9.gate_up(x, gate, up),
        "candidate": lambda: long_gate11.gate_up(x, gate, up),
    }
    checks = []
    for scale in (0.125, 1., 8.):
        x = rand(2033, 3584).unsqueeze(0) * scale
        ref = methods["reference"]().view(torch.int16)
        mismatches = {key: int((fn().view(torch.int16) != ref).sum())
                      for key, fn in methods.items() if key != "reference"}
        checks.append(dict(scale=scale, mismatches=mismatches))
        if any(mismatches.values()):
            raise ArithmeticError(checks)
    del ref
    for _ in range(12):
        for fn in methods.values():
            fn()
    orders = list(itertools.permutations(methods)) * 4
    random.Random(SEED).shuffle(orders)
    pairs = [{key: measure(methods[key]) for key in order} for order in orders]
    median = {key: statistics.median(row[key] for row in pairs) for key in methods}
    gain = {key: statistics.median(100 * (1 - row["candidate"] / row[key]) for row in pairs)
            for key in ("reference", "previous")}
    return dict(length=2033, bitwise_checks=checks, repeats=REPEATS, pairs_us=pairs,
                median_us=median, paired_reduction_pct=gain)


if __name__ == "__main__":
    if len(sys.argv) != 2 or Path(sys.argv[1]).exists():
        raise SystemExit("provide a new output path")
    torch.manual_seed(SEED)
    data = dict(
        source_sha256=hashlib.sha256(Path(long_gate11.__file__).read_bytes()).hexdigest(),
        torch=torch.__version__, triton=triton.__version__, device=torch.cuda.get_device_name(),
        card=os.environ.get("CARD"), seed=SEED, graph=False, tile=long_gate11.TILE,
        mode="random_bf16_cuda_events", **trial(),
    )
    with Path(sys.argv[1]).open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")
    print({k: v for k, v in data.items() if k != "pairs_us"})
