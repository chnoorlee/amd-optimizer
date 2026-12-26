"""Matched Qwen2.5-7B comparisons for single-copy in-kernel BF16 unpacking."""
import argparse
import gc
import hashlib
import os
import time
from importlib.metadata import version
from pathlib import Path

import torch

from . import bench11, chat, chat_validation, qwen
from .plan12 import load_plan
from .qwen_bench8 import _config, _one, _profile
from .qwen_decode8 import DecodePlan
from .storage import write_json


def sources():
    files = ("bench12.py", "plan12.py", "gemm12.py", "qwen_down9.py", "staged11.py", "embed12.py")
    hashes = bench11.sources()
    for name in files:
        data = Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def candidate(plan, tokenizer, config, text, *, inspect=False):
    pre = plan.prefill
    before = (*plan.counts8(), pre.calls, pre.down_calls, pre.restores)
    result = chat._request(plan.model, tokenizer, plan, config, text, True, inspect=inspect)
    row = result[0] if inspect else result
    n, m = config.max_new_tokens, row["input_length"]
    after = (*plan.counts8(), pre.calls, pre.down_calls, pre.restores)
    got = tuple(y - x for x, y in zip(before, after, strict=True))
    steps = 28 * max(0, min(n - 1, 4096 - m))
    direct = m in (52, 64, 2033)
    expect = (28 * (n - 1), steps, n, n, steps, 28 * direct, 28 * direct, 0 if direct else 84)
    if got != expect:
        raise RuntimeError(f"kernel counts {got} vs {expect}")
    row.update(zip(("rope_kv_calls", "gqa_calls", "head_calls", "argmax_calls", "read_calls",
                    "prefill_gate_calls", "prefill_down_calls", "restores"), got, strict=True))
    row["packed_calls"] = got[2]
    return result


def _trace(request, compare_single):
    """Check actual device events independently of Python call counters."""
    for case in _profile(request):
        long = case["output"]["input_length"] == 2033
        custom = case["custom"]
        single = compare_single and not custom
        expected = {
            "_direct_gate12": 28 * custom,
            "_direct_down12": 28 * custom,
            "_down9_merge": 28 * (custom and not long),
            "_materialize": 84 * single,
            "_lookup12": 8 * custom,
            "_prefill_gate": 28 * (single and not long),
            "_gate11": 28 * (single and long),
            "_down11": 28 * (single and long),
        }
        seen = {name: case["kernels"].get(name, 0) for name in expected}
        if seen != expected:
            print("unexpected GPU trace", seen, "expected", expected, flush=True)
            case["valid"] = False
        yield case


def sample_memory(plan, tokenizer):
    """Sample one resident model before loading the paired control."""
    def snapshot():
        torch.cuda.synchronize()
        return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved())

    data = dict(setup=snapshot(), trials=[])
    for task, text in chat.requests():
        for n in (1, 24, 48):
            config = _config(plan.model, tokenizer, n)
            warm = candidate(plan, tokenizer, config, text)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = snapshot()
            row = candidate(plan, tokenizer, config, text)
            if any(warm[key] != row[key] for key in ("ids", "text", "input_length")):
                raise RuntimeError("memory test outputs changed")
            data["trials"].append(dict(task=task, new_tokens=n, before=start, after=snapshot(), row=row))
    return data


def _jobs(args):
    controls = ("single",) if args.compare_single else ("stock", "lean_dispatch")
    for job in args.jobs or bench11.jobs(args.suite):
        control, count, pairs, seed, label = job.split(",")
        n, k, seed = int(count), int(pairs), int(seed)
        if (control not in controls or not 1 <= n <= 64 or not label.isalnum()
                or k < -2 or (k in (-1, 0)) != (control == "stock")
                or (k > 0 and k % 2)):
            raise ValueError(f"invalid paired benchmark job {job}")
        path = args.out / f"{args.suite}_{label}.json"
        if path.exists():
            raise FileExistsError(path)
        yield control, n, k, seed, path


@torch.inference_mode()
def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    plan, tokenizer, device, metadata, hf = load_plan(args)
    torch.cuda.synchronize()
    setup_ms = (time.perf_counter() - start) * 1000
    if not plan.prefill.single or plan.checked != 85 or plan.model.config._attn_implementation != "sdpa":
        raise RuntimeError("requires bit-checked single-copy storage and SDPA")
    common = dict(
        revision=12, sources=sources(), model=metadata, device=device,
        transformers=hf, kernels=version("kernels"), card=os.getenv("CARD"),
        visible=hashlib.sha256(os.getenv("CUDA_VISIBLE_DEVICES", "").encode()).hexdigest(),
        graph=False, compile=False, cache="dynamic", precision="bf16", batch=1,
        greedy=True, generation="GenerationMixin._sample", custom="direct", setup_ms=setup_ms,
        embedding=plan.embedding, storage=plan.storage, checked=plan.checked, checked_bytes=plan.checked_bytes,
        long_down=True, long_gate=True,
    )
    print("loaded direct", setup_ms, torch.cuda.memory_allocated(), flush=True)
    if args.memory or args.memory_only:
        memory = sample_memory(plan, tokenizer)
        bench11.save(args.out / f"{args.suite}_direct_memory.json", dict(**common, memory=memory))
        print("memory direct", memory["trials"][-1]["after"], flush=True)
    if args.memory_only:
        return

    if args.compare_single:
        other, _, dev, meta, stack = bench11.load_plan(args, "single")
        if other.storage != plan.storage or other.checked != plan.checked:
            raise RuntimeError("v11 and v12 did not pack the same projections")
    else:
        ref, _, dev, meta, stack = qwen.load_model(args)
        other = DecodePlan(ref, "lean_dispatch")
    if (dev, meta, stack) != (device, metadata, hf):
        raise RuntimeError("checkpoint or stack mismatch")

    for control, n, k, seed, path in _jobs(args):
        config = _config(plan.model, tokenizer, n)
        report = dict(**common, native=control, new_tokens=n, pairs=k, seed=seed,
                      cases=[], complete=False)
        print("start", path.name, flush=True)

        def request(text, custom, *, inspect=False):
            if custom:
                return candidate(plan, tokenizer, config, text, inspect=inspect)
            if control == "single":
                return bench11.candidate(other, tokenizer, config, text, inspect=inspect)
            result = _one(other.model, tokenizer, other, config, text,
                          inspect=inspect, stock=control == "stock")
            (result[0] if inspect else result)["restores"] = 0
            return result

        if k == -2:
            trials = _trace(request, args.compare_single)
        elif k <= 0:
            trials = chat_validation._equivalence(request, chat.requests() if k == -1 else None)
        else:
            trials = (
                chat._case(request, key, text, k, seed + i, require_exact=True)
                for i, (key, text) in enumerate(chat.requests()) if not args.only_long or key == "logs"
            )
        for case in trials:
            if k > 0:
                case["stable_positive"] = case.pop("accepted")
                case["meets_60"] = control == "lean_dispatch" and case["stable_positive"] and all(
                    case["timing"][field] >= 60 for field in (
                        "median_gain_pct", "median_ratio_gain_pct", "ci_low_pct",
                        "native_first_gain_pct", "custom_first_gain_pct",
                    )
                )
            report["cases"].append(case)
            write_json(path, report)
            if not case.get("valid", case.get("exact")):
                raise RuntimeError(f"validation failed in {path.name} for {case['task']}")
        if not report["cases"]:
            raise RuntimeError("no benchmark cases")
        report["complete"] = True
        write_json(path, report)
        print("complete", path.name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--backend", choices=["cuda", "rocm"], default="cuda")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--suite", choices=("main", "replica"), default="main")
    p.add_argument("--memory", action="store_true")
    p.add_argument("--memory-only", action="store_true")
    p.add_argument("--only-long", action="store_true", help="restrict positive-pair timing to logs")
    p.add_argument("--compare-single", action="store_true", help="use v11 single as control")
    p.add_argument("--jobs", nargs="+", help="control,tokens,pairs,seed,label (-2 profile, -1 stock, 0 extra)")
    args = p.parse_args()
    if args.compare_single and not args.jobs:
        p.error("--compare-single requires --jobs with control single")
    if args.memory_only and args.jobs:
        p.error("--memory-only cannot be combined with --jobs")
    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    run(args)


if __name__ == "__main__":
    main()
