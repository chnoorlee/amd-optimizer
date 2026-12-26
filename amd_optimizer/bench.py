"""Correctness checks, GPU timing and selection on a separate tuning input."""

import math
import random
import statistics
import time
from functools import partial

import torch

from .kernels import candidates, fused, reference
from .search import next_index


def device_info(expected):
    if not torch.cuda.is_available():
        raise RuntimeError("Requires a real ROCm or CUDA GPU. No CPU benchmark fallback.")
    backend = "rocm" if torch.version.hip else "cuda" if torch.version.cuda else None
    if backend != expected:
        raise RuntimeError(f"Requested {expected}, but PyTorch reports {backend}")
    import triton

    target = triton.runtime.driver.active.get_current_target()
    if target.backend != {"rocm": "hip", "cuda": "cuda"}[backend]:
        raise RuntimeError(f"PyTorch and Triton disagree: {backend} vs {target.backend}")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return dict(
        backend=backend,
        name=props.name,
        arch=str(target.arch),
        wave_size=target.warp_size,
        memory_bytes=props.total_memory,
        torch=str(torch.__version__),
        triton=triton.__version__,
        runtime=torch.version.hip or torch.version.cuda,
    )


def check(outputs, expected):
    """Require an exact rounded residual, finite values and two error bounds."""
    if isinstance(expected, torch.Tensor):
        return check_tensor(outputs, expected)
    y, summed = outputs
    ref, ref_sum = expected
    if any(
        a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
        for a, b in zip(outputs, expected)
    ):
        return dict(valid=False, reason="shape, dtype or device mismatch")
    if not torch.isfinite(ref_sum).all().item():
        return dict(valid=False, reason="nonfinite values")
    if not torch.equal(summed, ref_sum):
        return dict(valid=False, reason="unequal residual")
    return check_tensor(y, ref)


def check_tensor(y, ref):
    """Apply the same error bounds to a single projection or attention tensor."""
    if not isinstance(y, torch.Tensor) or (y.shape, y.dtype, y.device) != (
        ref.shape,
        ref.dtype,
        ref.device,
    ):
        return dict(valid=False, reason="shape, dtype or device mismatch")
    if not ref.numel() or not all(torch.isfinite(t).all().item() for t in (y, ref)):
        return dict(valid=False, reason="empty or nonfinite values")
    delta = y.float() - ref.float()
    max_abs = delta.abs().max().item()
    relative_l2 = delta.norm().item() / max(ref.float().norm().item(), 1e-12)
    peak_ratio = max_abs / max(ref.float().abs().max().item(), 1e-12)
    limit = {torch.float16: 0.002, torch.bfloat16: 0.016}[ref.dtype]
    return dict(
        valid=relative_l2 <= limit and peak_ratio <= 2 * limit,
        relative_l2=relative_l2,
        max_abs=max_abs,
        peak_ratio=peak_ratio,
    )


def prepare(fn, expected, protocol):
    """Warm first, then check the exact dispatch path that will be timed."""
    for _ in range(4):
        output = fn()
    if protocol["graph"]:
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
            # One replay per sample avoids repeated Python dispatch between calls.
            for _ in range(protocol["repeats"]):
                output = fn()
        fn = capture.replay
        fn()
    verdict = check(output, expected)
    # Captures need strong references to their static output tensors for replay.
    return fn, verdict, output


def sample(fn, protocol):
    repeats = protocol["repeats"]
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    # Both events are lazily initialized on first record.
    start.record()
    stop.record()
    start.record()
    for _ in range(1 if protocol["graph"] else repeats):
        fn()
    stop.record()
    stop.synchronize()
    value = start.elapsed_time(stop) * 1000.0 / repeats
    if not math.isfinite(value) or value <= 0:
        raise RuntimeError("invalid event duration")
    return value


def search(space, build, inputs, expected, protocol, hint=None):
    """Run a finite GP search or revalidate a previous choice from this exact space."""
    features = [cfg.features() for cfg in space]
    by_name = {cfg.key(): i for i, cfg in enumerate(space)}
    if not space or len(by_name) != len(space):
        raise ValueError("need a nonempty space of distinct configurations")
    observed, failed, trials = {}, set(), []
    started = time.perf_counter()
    for step in range(min(protocol["budget"], len(space))):
        cached = step == 0 and hint in by_name
        i = by_name[hint] if cached else next_index(features, observed, failed)
        cfg = space[i]
        strategy = "cache" if cached else "initial" if len(observed) < 3 else "gp"
        trial = dict(config=cfg.key(), strategy=strategy)
        trials.append(trial)
        try:
            fn = partial(build(cfg), *inputs)
            run, verdict, outputs = prepare(fn, expected, protocol)
            trial.update(verdict)
            if verdict["valid"]:
                samples = [sample(run, protocol) for _ in range(5)]
                observed[i] = statistics.median(samples)
                trial.update(samples_us=samples, median_us=observed[i])
                if cached:
                    break
                continue
        except Exception as exc:
            trial.update(valid=False, reason=type(exc).__name__)
            print(f"Rejected {cfg.key()}: {exc}", flush=True)
        failed.add(i)
    winner = space[min(observed, key=observed.get)] if observed else None
    return winner, dict(
        available=len(space),
        trials=trials,
        seconds=time.perf_counter() - started,
        best=winner.key() if winner is not None else None,
    )


def tune(args, norm, device, protocol, hint=None):
    space = candidates(args[0].shape[-1], device["backend"], device["wave_size"])
    expected = reference(*args, norm.weight, norm.eps)
    return search(
        space,
        lambda cfg: partial(fused, weight=norm.weight, eps=norm.eps, config=cfg),
        args,
        expected,
        protocol,
        hint,
    )


def evaluate(methods, args, expected, protocol):
    """Independently validate and retime on held-out inputs in shuffled rounds."""
    records, ready = {}, {}
    for name, module in methods.items():
        try:
            run, verdict, outputs = prepare(partial(module, *args), expected, protocol)
        except Exception as exc:
            print(f"{name} failed: {exc}", flush=True)
            records[name] = dict(valid=False, reason=type(exc).__name__)
            continue
        records[name] = verdict
        if verdict["valid"]:
            ready[name] = (run, outputs)
            verdict["samples_us"] = []
    rng = random.Random(protocol["seed"])
    order = list(ready)
    for _ in range(protocol["rounds"]):
        rng.shuffle(order)
        for name in order:
            run, _outputs = ready[name]
            run()
            records[name]["samples_us"].append(sample(run, protocol))
    for name in ready:
        record = records[name]
        record["median_us"] = statistics.median(record["samples_us"])
    return records


def profile_native(model, args):
    """Rank eager PyTorch ops by self device time, outside timed comparisons."""
    from torch.profiler import ProfilerActivity, profile

    if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        return dict(status="device profiling unavailable")
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        for _ in range(5):
            model(*args)
        torch.cuda.synchronize()
    by_time = sorted(
        (
            (op.self_device_time_total, op.key)
            for op in profiler.key_averages()
            if op.key.startswith("aten::") and op.self_device_time_total > 0
        ),
        reverse=True,
    )
    return dict(
        status="ok" if by_time else "no device events",
        top_ops=[dict(op=name, self_us_per_forward=us / 5) for us, name in by_time[:8]],
    )
