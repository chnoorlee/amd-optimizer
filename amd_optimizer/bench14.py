"""Matched Qwen2.5-7B comparisons for direct packed attention and MLP."""
import argparse
import gc
import hashlib
import os
import time
from importlib.metadata import version
from pathlib import Path

import torch

from . import bench11, bench12, bench13, chat, chat_validation, qwen
from .plan14 import load_plan
from .qwen_bench8 import _config, _one, _profile
from .qwen_decode8 import DecodePlan
from .storage import write_json


def sources():
    files = ("bench14.py", "plan14.py", "gemm14.py", "attention14.py", "decode14.py")
    hashes = bench13.sources()
    for name in files:
        data = Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def candidate(plan, tokenizer, config, text, *, inspect=False):
    # Keep readback and instrumentation outside chat._request's timed region.
    ops = (*plan.gemvs, *plan.outs)
    before = [(op.calls, op.restores, op.gemm_calls) for op in ops]
    result = bench12.candidate(plan, tokenizer, config, text, inspect=inspect)
    row = result[0] if inspect else result
    deltas = [(op.calls - c, op.restores - r, op.gemm_calls - g)
              for op, (c, r, g) in zip(ops, before, strict=True)]
    direct = row["input_length"] in (52, 64, 2033)
    if deltas != [(config.max_new_tokens - 1, int(not direct), int(direct))] * 56:
        raise RuntimeError(f"unexpected attention calls and restores {deltas}")
    row["attention_mv_calls"], row["attention_restores"], row["attention_gemm_calls"] = (
        sum(col) for col in zip(*deltas, strict=True)
    )
    return result


def _trace(request, control):
    """Check actual device events independently of Python call counters."""
    for case in _profile(request):
        long = case["output"]["input_length"] == 2033
        custom = case["custom"]
        direct = control == "direct" and not custom
        mma = control == "mma" and not custom
        packed = direct or mma or custom
        steps = 28 * 7
        expected = {
            "_mma_gate14": 28 * custom,
            "_mma_down14": 28 * custom,
            "_attention_mm14": 56 * custom,
            "_mma_gate13": 28 * mma,
            "_mma_down13": 28 * mma,
            "_stripe_gate13": steps * mma,
            "_stripe_down13": steps * mma,
            "_direct_gate12": 28 * direct,
            "_direct_down12": 28 * direct,
            "_pair_gate14": steps * custom,
            "_pair_down14": steps * custom,
            "_sparse_gate": steps * direct,
            "_sparse_down": steps * direct,
            "_qkv": steps * direct,
            "_project": steps * direct,
            "_down9_merge": 28 * (packed and not long),
            "_materialize": 56 * mma,
            "_restore13": 0,
            "_attention_mv13": 2 * steps * (mma or custom),
            "_lookup12": 8 * packed,
            "_sparse_head": 8 * packed,
            "_head_merge": 8 * packed,
            "_gqa": steps * packed,
            "_prefill_gate": 0, "_gate11": 0, "_down11": 0,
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
    controls = (args.compare,) if args.compare else ("stock", "lean_dispatch")
    for job in args.jobs or bench11.jobs(args.suite):
        control, count, pairs, seed, label = job.split(",")
        n, k, seed = int(count), int(pairs), int(seed)
        if (control not in controls or not 1 <= n <= 64 or not label.isalnum()
                or k < -2 or (k == -2 and n != 8) or (k in (-1, 0)) != (control == "stock")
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
    if len(plan.attention_storage) != 56 or sum(op["checked"] for op in plan.attention_storage) != 112:
        raise RuntimeError("requires bit checks for all attention projections")
    common = dict(
        revision=14, sources=sources(), model=metadata, device=device,
        transformers=hf, kernels=version("kernels"), card=os.getenv("CARD"),
        visible=hashlib.sha256(os.getenv("CUDA_VISIBLE_DEVICES", "").encode()).hexdigest(),
        graph=False, compile=False, cache="dynamic", precision="bf16", batch=1,
        greedy=True, generation="GenerationMixin._sample", custom="register", setup_ms=setup_ms,
        embedding=plan.embedding, storage=plan.storage, checked=plan.checked, checked_bytes=plan.checked_bytes,
        long_down=True, long_gate=True, attention_storage=plan.attention_storage,
    )
    print("loaded register", setup_ms, torch.cuda.memory_allocated(), flush=True)
    if args.memory or args.memory_only:
        memory = sample_memory(plan, tokenizer)
        bench11.save(args.out / f"{args.suite}_register_memory.json", dict(**common, memory=memory))
        print("memory register", memory["trials"][-1]["after"], flush=True)
    if args.memory_only:
        return

    if args.compare:
        paired = bench12 if args.compare == "direct" else bench13
        other, _, dev, meta, stack = paired.load_plan(args)
        if args.compare == "mma" and other.attention_storage != plan.attention_storage:
            raise RuntimeError("v13 attention storage mismatch")
        if (other.storage != plan.storage or other.checked != plan.checked
                or other.embedding != plan.embedding):
            raise RuntimeError("paired storage mismatch for MLP, head or embedding")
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
            if args.compare:
                return paired.candidate(other, tokenizer, config, text, inspect=inspect)
            result = _one(other.model, tokenizer, other, config, text,
                          inspect=inspect, stock=control == "stock")
            (result[0] if inspect else result)["restores"] = 0
            return result

        if k == -2:
            trials = _trace(request, control)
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
    group = p.add_mutually_exclusive_group()
    group.add_argument("--compare-direct", action="store_const", dest="compare", const="direct")
    group.add_argument("--compare-mma", action="store_const", dest="compare", const="mma")
    p.add_argument("--jobs", nargs="+", help="control,tokens,pairs,seed,label (-2 profile, -1 stock, 0 extra)")
    args = p.parse_args()
    if args.compare and not args.jobs:
        p.error(f"--compare-{args.compare} requires --jobs with control {args.compare}")
    if args.memory_only and args.jobs:
        p.error("--memory-only cannot be combined with --jobs")
    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    run(args)


if __name__ == "__main__":
    main()
