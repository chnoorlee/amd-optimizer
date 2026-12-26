"""Measure single-copy and latency-oriented 7B kernels under matched dispatch."""
import argparse
import gc
import hashlib
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import torch

from . import chat, chat_validation, packed_bench, qwen
from .plan11 import load_plan
from .qwen_bench8 import _config, _one, _profile
from .qwen_decode8 import DecodePlan
from .storage import write_json


def sources():
    files = ("plan11.py", "bench11.py", "single11.py", "long_down11.py", "long_gate11.py")
    return {**packed_bench.sources(), **{
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in files
    }}


def candidate(plan, tokenizer, config, text, *, inspect=False):
    pre = plan.prefill
    before = (*plan.counts8(), pre.calls, pre.down_calls, pre.restores)
    result = chat._request(plan.model, tokenizer, plan, config, text, True, inspect=inspect)
    row = result[0] if inspect else result
    n, m = config.max_new_tokens, row["input_length"]
    after = (*plan.counts8(), pre.calls, pre.down_calls, pre.restores)
    got = tuple(y - x for x, y in zip(before, after, strict=True))
    steps = 28 * max(0, min(n - 1, 4096 - m))
    expect = (28 * (n - 1), steps, n, n, steps, 28 * (m in (52, 64, 2033)),
              28 * (m == 2033 and pre.long_down), 84 * pre.single)
    if got != expect:
        raise RuntimeError(f"kernel counts {got} vs {expect}")
    row.update(zip(("rope_kv_calls", "gqa_calls", "head_calls", "argmax_calls", "read_calls",
                    "prefill_gate_calls", "prefill_down_calls", "restores"), got, strict=True))
    row["packed_calls"] = got[2]
    return result


def sample_memory(plan, tokenizer, mode):
    """Isolated-process allocated and reserved bytes, excluding the paired control."""
    def snapshot():
        torch.cuda.synchronize()
        return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved())

    data = dict(setup=snapshot(), trials=[])
    for task, text in chat.requests():
        for n in (1, 24, 48):
            config = _config(plan.model, tokenizer, n)
            def run():
                if mode == "packed":
                    return _one(plan.model, tokenizer, plan, config, text)
                return candidate(plan, tokenizer, config, text)
            warm = run()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = snapshot()
            row = run()
            if any(warm[key] != row[key] for key in ("ids", "text", "input_length")):
                raise RuntimeError("memory test outputs changed")
            data["trials"].append(dict(task=task, new_tokens=n, before=start, after=snapshot(), row=row))
    return data


def save(path, report):
    if path.exists():
        raise FileExistsError(path)
    write_json(path, report)


def jobs(suite):
    path = Path(__file__).parent.parent / "results/packed/jobs.json"
    for job in json.loads(path.read_text())[suite].split():
        if job.startswith(("stock,", "lean_dispatch,")) and not job.endswith(",profile"):
            yield job


@torch.inference_mode()
def run(args):
    out, prefix, mode = args.out, args.suite, args.mode
    out.mkdir(exist_ok=True, parents=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if mode == "packed":
        model, tokenizer, device, metadata, hf = qwen.load_model(args)
        plan = packed_bench.PackedPlan(model)
    else:
        plan, tokenizer, device, metadata, hf = load_plan(
            args, mode, long_gate=not args.old_gate, long_down=not args.native_down
        )
    torch.cuda.synchronize()
    common = dict(
        revision=11, sources=sources(), model=metadata, device=device,
        transformers=hf, kernels=version("kernels"), card=os.getenv("CARD"),
        visible=hashlib.sha256(os.getenv("CUDA_VISIBLE_DEVICES", "").encode()).hexdigest(),
        graph=False, compile=False, cache="dynamic", precision="bf16", batch=1,
        greedy=True, generation="GenerationMixin._sample", custom=mode,
        setup_ms=(time.perf_counter() - start) * 1000,
    )
    if mode != "packed":
        common.update(storage=plan.storage, checked=plan.checked, checked_bytes=plan.checked_bytes,
                      long_down=plan.prefill.long_down, long_gate=plan.prefill.long_gate)
    print("loaded", mode, common["setup_ms"], torch.cuda.memory_allocated(), flush=True)
    if args.memory:
        memory = sample_memory(plan, tokenizer, mode)
        save(out / f"{prefix}_{mode}_memory.json", dict(**common, memory=memory))
        print("memory", mode, memory["trials"][-1]["after"])
    if mode == "packed" or args.memory_only:
        return
    # The native control has its own unchanged checkpoint. Both models stay
    # resident on the same device for all randomized, order-balanced pairs.
    ref, _, ref_device, ref_meta, ref_hf = qwen.load_model(args)
    if (ref_device, ref_meta, ref_hf) != (device, metadata, hf):
        raise RuntimeError("checkpoint or stack mismatch")
    control_plan = (packed_bench.PackedPlan(ref) if args.compare_packed
                    else DecodePlan(ref, "lean_dispatch"))
    only_long = args.only_long
    for job in (args.jobs or jobs(prefix)):
        control, count, pairs, seed, label = job.split(",")
        n, k, seed = int(count), int(pairs), int(seed)
        if (not 1 <= n <= 64 or k < -2 or (k > 0 and k % 2)
                or (k in (-1, 0)) != (control == "stock") or not label.isalnum()
                or control not in ("stock", "packed" if args.compare_packed else "lean_dispatch")):
            raise ValueError("invalid paired benchmark job")
        path = out / f"{prefix}_{label}.json"
        if path.exists():
            raise FileExistsError(path)
        config = _config(plan.model, tokenizer, n)
        report = dict(**common, native=control, new_tokens=n, pairs=k, seed=seed,
                      cases=[], complete=False)
        print("start", prefix, job, flush=True)

        def request(text, custom, *, inspect=False):
            if custom:
                return candidate(plan, tokenizer, config, text, inspect=inspect)
            result = _one(ref, tokenizer, control_plan, config, text,
                          inspect=inspect, stock=control == "stock")
            (result[0] if inspect else result)["restores"] = 0
            return result

        if k == -2:
            trials = _profile(request)
        elif k <= 0:
            trials = chat_validation._equivalence(request, chat.requests() if k == -1 else None)
        else:
            trials = (
                chat._case(request, key, text, k, seed + i, require_exact=True)
                for i, (key, text) in enumerate(chat.requests()) if not only_long or key == "logs"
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
                raise RuntimeError("exactness failed")
        report["complete"] = True
        write_json(path, report)
        print("complete", job, flush=True)



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--backend", choices=["cuda", "rocm"], default="cuda")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--suite", choices=("main", "replica"), required=True)
    p.add_argument("--mode", choices=("single", "fast", "packed"), required=True)
    p.add_argument("--old-gate", action="store_true")
    p.add_argument("--native-down", action="store_true")
    p.add_argument("--memory", action="store_true")
    p.add_argument("--memory-only", action="store_true")
    p.add_argument("--only-long", action="store_true")
    p.add_argument("--compare-packed", action="store_true")
    p.add_argument("--jobs", nargs="+", help="control,tokens,pairs,seed,label")
    args = p.parse_args()
    args.memory |= args.memory_only
    if args.mode == "packed" and not args.memory_only:
        p.error("use --mode packed for --memory-only")
    if args.compare_packed and (args.mode != "single" or not args.jobs):
        p.error("comparison requires --mode single and --jobs")
    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    run(args)


if __name__ == "__main__":
    main()
