"""Matched Qwen2.5-7B comparisons for staged lossless MLP tiles."""
import argparse
import hashlib
import os
import time
from importlib.metadata import version
from pathlib import Path

import torch

from . import bench11, bench12, bench14, bench15, chat, chat_validation, qwen
from .plan16 import load_plan
from .qwen_bench8 import _config, _one, _profile
from .qwen_decode8 import DecodePlan
from .storage import write_json


def sources():
    files = ("bench16.py", "plan16.py", "gemm16.py")
    hashes = bench15.sources()
    for name in files:
        data = Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def _trace(request, control):
    """Verify actual GPU events apart from the Python counters."""
    for case in _profile(request):
        arm = "reuse" if case["custom"] else control
        long = case["output"]["input_length"] == 2033
        steps = 28 * 7
        expected = {}
        if arm != "lean_dispatch":
            expected.update(_lookup12=8, _norm=57, _rotate=28, _sparse_head=8, _head_merge=8,
                            _norm7=57 * 7, _gqa=steps)
            if long:
                expected["_merge"] = steps
            else:
                expected["_down9_merge"] = 28
        if arm == "direct":
            expected.update(_direct_gate12=28, _direct_down12=28, _sparse_gate=steps,
                            _sparse_down=steps, _qkv=steps, _project=steps)
        elif arm in ("reuse", "tile"):
            expected.update(_pair_gate14=steps, _pair_down14=steps, _attention_mv13=2 * steps,
                            _attention_mm15=56)
            if arm == "reuse" and long:
                expected.update(_stage16=336, _mma_gate16=224, _mma_down16=112)
            else:
                expected.update(_mma_gate14=28, _mma_down14=28)
        seen = {name: n for name, n in case["kernels"].items() if name.startswith("_")}
        if seen != expected:
            print("unexpected GPU trace", seen, "expected", expected, flush=True)
            case["valid"] = False
        yield case


def _comparison_jobs(control):
    # Distinct seeds for the two controls and both native suites.
    start = {"direct": 16001, "tile": 16101}[control]
    return [f"{control},{n},12,{start + 10 * i},inc{n}" for i, n in enumerate((1, 24, 48))] + [
        f"{control},8,-2,0,profile"
    ]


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
        revision=16, sources=sources(), model=metadata, device=device,
        transformers=hf, kernels=version("kernels"), card=os.getenv("CARD"),
        visible=hashlib.sha256(os.getenv("CUDA_VISIBLE_DEVICES", "").encode()).hexdigest(),
        graph=False, compile=False, cache="dynamic", precision="bf16", batch=1,
        greedy=True, generation="GenerationMixin._sample", custom="reuse", setup_ms=setup_ms,
        embedding=plan.embedding, storage=plan.storage, checked=plan.checked, checked_bytes=plan.checked_bytes,
        long_down=True, long_gate=True, attention_storage=plan.attention_storage,
    )
    print("loaded reuse", setup_ms, torch.cuda.memory_allocated(), flush=True)
    if args.memory or args.memory_only:
        memory = bench14.sample_memory(plan, tokenizer)
        bench11.save(args.out / f"{args.suite}_reuse_memory.json", dict(**common, memory=memory))
        print("memory reuse", memory["trials"][-1]["after"], flush=True)
    if args.memory_only:
        return

    if args.compare:
        load_control, request_control = (
            (bench12.load_plan, bench12.candidate) if args.compare == "direct"
            else (bench15.load_plan, bench14.candidate)
        )
        other, _, dev, meta, stack = load_control(args)
        if args.compare == "tile" and other.attention_storage != plan.attention_storage:
            raise RuntimeError("v15 attention storage mismatch")
        if (other.storage != plan.storage or other.checked != plan.checked
                or other.embedding != plan.embedding):
            raise RuntimeError("paired storage mismatch for MLP, head or embedding")
    else:
        ref, _, dev, meta, stack = qwen.load_model(args)
        other = DecodePlan(ref, "lean_dispatch")
    if (dev, meta, stack) != (device, metadata, hf):
        raise RuntimeError("checkpoint or stack mismatch")

    for control, n, k, seed, path in bench14._jobs(args):
        config = _config(plan.model, tokenizer, n)
        report = dict(**common, native=control, new_tokens=n, pairs=k, seed=seed,
                      cases=[], complete=False)
        print("start", path.name, flush=True)

        def request(text, custom, *, inspect=False):
            if custom:
                return bench14.candidate(plan, tokenizer, config, text, inspect=inspect)
            if args.compare:
                return request_control(other, tokenizer, config, text, inspect=inspect)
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
    group.add_argument("--compare-tile", action="store_const", dest="compare", const="tile")
    p.add_argument("--jobs", nargs="+", help="control,tokens,pairs,seed,label (-2 profile, -1 stock, 0 extra)")
    args = p.parse_args()
    if args.compare and args.suite != "main":
        p.error("comparisons require --suite main")
    if args.compare and not args.jobs:
        args.jobs = _comparison_jobs(args.compare)
    if not args.jobs and not args.memory_only:
        args.jobs = [*bench11.jobs(args.suite), "lean_dispatch,8,-2,0,profile"]
    if args.memory_only and args.jobs:
        p.error("--memory-only cannot be combined with --jobs")
    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    run(args)


if __name__ == "__main__":
    main()
