"""Search fused 2033-token Down GEMMs, then validate on new random tensors.

python results/lean11/down_search.py runs/down_search.json
python -S results/lean11/down_search.py --check runs/down_search.json
"""
import argparse
from functools import lru_cache
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
import random
from statistics import median
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
TUNE_SEED, HOLDOUT_SEED = 116731, 116732
SCALES = [0.125, 1., 8.]
CONTROLS = ["native", "down11"]
TUNE_ROUNDS, TUNE_REPEATS, FINAL_REPEATS = 6, 6, 20


def configurations():
    """Two MMA orientations, three cache group sizes, three reduction loops."""
    configs = {}
    for a, b in ((64, 128), (128, 64)):
        for group in (4, 8, 16):
            for mode in ("pair", "swap", "transpose"):
                configs[f"{mode}_{a}_{group}"] = [a, b, group, 4, 3, mode]
        configs[f"shallow_{a}"] = [a, b, 8, 4, 2, "pair"]
    return configs


@lru_cache(maxsize=1)
def kernel():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _trial(X, W, R, Y, A: tl.constexpr, B: tl.constexpr, G: tl.constexpr,
               SWAP: tl.constexpr, TRANSPOSE: tl.constexpr):
        pid = tl.program_id(0)
        rows = (pid // (G * (3584 // B)) * G + pid % G) * A + tl.arange(0, A)
        cols = pid // G % (3584 // B) * B + tl.arange(0, B)
        valid = rows < 2033
        t = tl.arange(0, 32)
        xp = X + tl.where(valid, rows, 0)[:, None] * 18944 + t[None, :]
        wp = W + cols[:, None] * 18944 + t[None, :]
        # Keep the reduction in the chosen orientation across all five partitions.
        # Transposed trials swap the MMA operands and transpose only the result.
        P: tl.constexpr = B if TRANSPOSE else A
        Q: tl.constexpr = A if TRANSPOSE else B
        total = tl.full((P, Q), 0., tl.bfloat16)
        for part in range(5):
            count = tl.minimum(60, 296 - 60 * part)
            if TRANSPOSE:
                left = wp + part * 3840
                right = xp + part * 3840
            else:
                left = xp + part * 3840
                right = wp + part * 3840
            a = tl.full((P, Q), 0., tl.float32)
            b = tl.full((P, Q), 0., tl.float32)
            # Disable extra accumulator buffers to limit register pressure.
            # Even and odd 32-wide K stripes have separate FP32 sums.
            if SWAP:
                for k in tl.range(2 * count, loop_unroll_factor=2,
                                  disallow_acc_multi_buffer=True):
                    a, b = b, tl.dot(tl.load(left), tl.trans(tl.load(right)), a)
                    left += 32
                    right += 32
            else:
                for k in tl.range(count, disallow_acc_multi_buffer=True):
                    a = tl.dot(tl.load(left), tl.trans(tl.load(right)), a)
                    b = tl.dot(tl.load(left + 32), tl.trans(tl.load(right + 32)), b)
                    left += 64
                    right += 64
            total = (total.to(tl.float32) + (a + b)).to(tl.bfloat16)
        offset = rows[:, None] * 3584 + cols[None, :]
        skip = tl.load(R + offset, mask=valid[:, None], other=0)
        if TRANSPOSE:
            projected = tl.trans(total)
        else:
            projected = total
        tl.store(Y + offset, skip + projected, mask=valid[:, None])

    return _trial


def inputs(torch, down, seed):
    """Create fixed data for one phase only. Return closures for each variant."""
    torch.manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    w = rand(3584, 18944)

    def methods(scale):
        x = rand(1, 2033, 18944) * scale
        r = rand(1, 2033, 3584)

        def candidate(config):
            a, b, g, warps, stages, mode = config

            def run():
                y = torch.empty_like(r)
                kernel()[(2048 // a * (3584 // b),)](
                    x, w, r, y, a, b, g, mode == "swap", mode == "transpose",
                    num_warps=warps, num_stages=stages,
                )
                return y

            return run

        return {"native": lambda: r + torch.nn.functional.linear(x, w),
                "down11": lambda: down.down_residual(x, w, r),
                **{name: candidate(cfg) for name, cfg in configurations().items()}}

    return methods


def check_bits(torch, make, names, catch=False):
    mismatches = {name: [] for name in names}
    failed = {}
    for scale in SCALES:
        ops = make(scale)
        expected = ops["native"]().view(torch.int16)
        for name in names:
            if name in failed:
                continue
            try:
                result = ops[name]().view(torch.int16)
                errors = int((result != expected).sum().item())
            except Exception as exc:
                if not catch or name in CONTROLS:
                    raise
                # Keep compiler diagnostics anonymous. A failing context will
                # also fail the next reference call and stop the experiment.
                failed[name] = f"execution error ({type(exc).__name__})"
                continue
            mismatches[name].append(errors)
            if errors:
                failed[name] = f"{errors} bit mismatches at scale {scale}"
            if catch and scale == SCALES[0]:
                print("checked", name, "errors", errors, flush=True)
    return ops, mismatches, failed


def orders(names, tune):
    if not tune:
        result = list(permutations(names)) * 4
        random.Random(HOLDOUT_SEED).shuffle(result)
        return [list(order) for order in result]
    rng = random.Random(TUNE_SEED)
    result = []
    for _ in range(TUNE_ROUNDS // 2):
        order = rng.sample(names, len(names))
        result.extend([order, order[::-1]])
    return result


def measure(torch, ops, names, tune):
    repeats = TUNE_REPEATS if tune else FINAL_REPEATS
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(3 if tune else 20):
        for name in names:
            ops[name]()
    samples = []
    for order in orders(names, tune):
        times = {}
        for name in order:
            fn = ops[name]
            start.record()
            for _ in range(repeats):
                fn()
            end.record()
            end.synchronize()
            times[name] = start.elapsed_time(end) * 1000 / repeats
        samples.append(dict(order=order, us=times))
    return samples


def summarize(samples, names, tune):
    if [row["order"] for row in samples] != orders(names, tune):
        raise ValueError("incomplete or reordered samples")
    for row in samples:
        if set(row["us"]) != set(names) or not all(
            type(t) in (int, float) and 0 < t and math.isfinite(t) for t in row["us"].values()
        ):
            raise ValueError("invalid event timing")
    medians = {key: median(row["us"][key] for row in samples) for key in names}
    gains = {
        name: {
            ref: median(100 * (1 - row["us"][name] / row["us"][ref]) for row in samples)
            for ref in CONTROLS
        }
        for name in names[2:]
    }
    return dict(median_us=medians, paired_reduction_pct=gains)


def metadata():
    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    return dict(script_sha256=digest(__file__),
                down11_sha256=digest(ROOT / "amd_optimizer" / "long_down11.py"),
                graph=False, mode="random_bf16_cuda_events", length=2033, scales=SCALES,
                timed_scale=SCALES[-1], tune_seed=TUNE_SEED, validation_seed=HOLDOUT_SEED,
                tune_repeats=TUNE_REPEATS, validation_repeats=FINAL_REPEATS,
                configs=configurations())


def winner(summary):
    return min(summary["paired_reduction_pct"], key=summary["median_us"].get)


def check(data):
    if any(data.get(key) != val for key, val in metadata().items()):
        raise ValueError("source or protocol mismatch")
    tune = data["search"]
    valid = [name for name in configurations() if name not in tune["failed"]]
    selected = data["selected"]
    if selected not in valid or not set(tune["failed"]) <= configurations().keys():
        raise ValueError("invalid or failed configuration")
    for phase, names, tuning in ((tune, CONTROLS + valid, True),
                                 (data["validation"], CONTROLS + [selected], False)):
        if phase.get("failed") and not tuning:
            raise ValueError("validation failed")
        if any(phase["mismatched_elements"][key] != [0] * len(SCALES) for key in names[1:]):
            raise ValueError("missing bitwise evidence")
        summary = summarize(phase["samples"], names, tuning)
        if summary != phase["summary"] or (tuning and selected != winner(summary)):
            raise ValueError("summary or winner mismatch")
    print("validated", selected, data["validation"]["summary"], flush=True)


def run(path):
    start = time.perf_counter()
    sys.path.insert(0, str(ROOT))
    import torch
    import triton
    from amd_optimizer import long_down11 as down
    from amd_optimizer.storage import write_json

    data = dict(**metadata(), device=torch.cuda.get_device_name(), torch=torch.__version__,
                triton=triton.__version__, default_tile=list(down.TILE))
    with torch.inference_mode():
        for tuning, key, seed in ((True, "search", TUNE_SEED),
                                  (False, "validation", HOLDOUT_SEED)):
            names = list(configurations()) if tuning else [data["selected"]]
            ops, counts, failed = check_bits(torch, inputs(torch, down, seed),
                                             ["down11"] + names, catch=tuning)
            phase = data[key] = dict(mismatched_elements=counts, failed=failed)
            eligible = CONTROLS + [name for name in names if name not in failed]
            if "down11" in failed or len(eligible) == 2:
                write_json(path, data)
                raise RuntimeError(f"no eligible comparison: {failed}")
            samples = measure(torch, ops, eligible, tuning)
            summary = summarize(samples, eligible, tuning)
            phase.update(samples=samples, summary=summary)
            if tuning:
                data["selected"] = winner(summary)
                print("selected", data["selected"], summary["median_us"], flush=True)
            data["elapsed_s"] = time.perf_counter() - start
            write_json(path, data)
    check(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute recorded timings offline")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.check:
        check(json.loads(args.path.read_text(encoding="utf-8")))
    elif args.path.exists():
        parser.error("provide a new output path")
    else:
        run(args.path)
