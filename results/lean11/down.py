"""Compare long Down kernels using identical BF16 inputs and balanced order."""
import hashlib
import itertools
import random
import statistics
import sys
from pathlib import Path

import torch
import triton

from amd_optimizer import long_down11, qwen_down9
from amd_optimizer.storage import write_json

SEED = 203311
REPEATS = 20


def measure(fn):
    start, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(REPEATS):
        fn()
    finish.record()
    finish.synchronize()
    return start.elapsed_time(finish) * 1000 / REPEATS


@torch.inference_mode()
def run():
    torch.manual_seed(SEED)
    scales = (0.125, 1.0, 8.0)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    weight = rand(3584, 18944)

    def native():
        return residual + torch.nn.functional.linear(x, weight)

    def previous():
        return qwen_down9.down_residual(x, weight, residual)

    def fused():
        return long_down11.down_residual(x, weight, residual)

    ops = {"native": native, "down9": previous, "down11": fused}
    errors = {"down9": [], "down11": []}
    for scale in scales:
        x = rand(1, 2033, 18944) * scale
        residual = rand(1, 2033, 3584)
        expected = native().view(torch.int16)
        for name, counts in errors.items():
            counts.append(int((ops[name]().view(torch.int16) != expected).sum().item()))
    if any(any(counts) for counts in errors.values()):
        raise RuntimeError(f"bitwise comparison failed {errors}")

    for _ in range(20):
        for fn in ops.values():
            fn()
    orders = list(itertools.permutations(ops)) * 4
    random.Random(SEED).shuffle(orders)
    samples = []
    for order in orders:
        times = {name: measure(ops[name]) for name in order}
        samples.append({"order": order, "us": times})
    medians = {key: statistics.median(row["us"][key] for row in samples) for key in ops}
    gains = {
        key: statistics.median(
            100 * (1 - row["us"]["down11"] / row["us"][key]) for row in samples
        )
        for key in ("native", "down9")
    }

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    return dict(
        device=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
        source_sha256=digest(long_down11.__file__), previous_sha256=digest(qwen_down9.__file__),
        script_sha256=digest(__file__), mode="random_bf16_cuda_events", seed=SEED,
        graph=False, length=2033, repeats=REPEATS, scales=scales,
        mismatched_elements=errors, samples=samples, median_us=medians, median_gain_pct=gains,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2 or Path(sys.argv[1]).exists():
        raise SystemExit("provide a new output path")
    data = run()
    write_json(Path(sys.argv[1]), data)
    print({k: v for k, v in data.items() if k != "samples"})
