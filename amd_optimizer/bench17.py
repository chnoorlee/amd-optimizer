"""Paired Qwen2.5-7B runs with on-chip prefill, fixed generation and no graph replay."""
import argparse
import hashlib
import os
import time
from importlib.metadata import version
from pathlib import Path

import torch

from . import bench11, bench12, bench14, bench16, chat, chat_validation, plan17, qwen
from .qwen_bench8 import _config, _one, _profile
from .qwen_decode8 import DecodePlan
from .storage import write_json


def sources(wide=False):
    hashes = bench16.sources()
    names = ["bench17.py", "plan17.py", "gemm17.py", "attention17.py"]
    if wide:
        names.extend(["gemm18.py", "attention18.py"])
    for name in names:
        data = Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def _comparison_jobs(control, suite, wide=False):
    if wide:
        start = {"direct": 18001, "reuse": 18101, "onchip": 18401}[control]
    else:
        start = {"direct": 17001, "reuse": 17101}[control]
    lengths = (1, 24, 48)
    order = lengths
    if suite == "replica":
        start += 200
        order = lengths[::-1]
    for n in order:
        seed = start + 10 * lengths.index(n)
        yield f"{control},{n},12,{seed},inc{n}"
    yield f"{control},8,-2,0,profile"


def _expected(arm, long):
    """Launch counts for _profile's eight-token trajectory, including seven decode steps."""
    if arm == "lean_dispatch":
        return {}
    steps = 28 * 7
    expected = dict(_lookup12=8, _norm=57, _rotate=28, _sparse_head=8, _head_merge=8,
                    _norm7=57 * 7, _gqa=steps)
    if long:
        expected["_merge"] = steps
    else:
        expected["_down9_merge"] = 28
    if arm == "direct":
        expected.update(_direct_gate12=28, _direct_down12=28, _sparse_gate=steps,
                        _sparse_down=steps, _qkv=steps, _project=steps)
        return expected
    expected.update(_pair_gate14=steps, _pair_down14=steps, _attention_mv13=2 * steps,
                    _attention_mm15=56)
    if arm == "reuse" and long:
        expected.update(_stage16=336, _mma_gate16=224, _mma_down16=112)
    elif arm == "reuse":
        expected.update(_mma_gate14=28, _mma_down14=28)
    elif arm in ("onchip", "wide"):
        expected.update(_mma_gate17=28, _mma_down17=28)
        if not long:
            expected.update(_attention_mm15=28, _attention_o17=28)
            if arm == "wide":
                del expected["_down9_merge"], expected["_mma_down17"]
                expected["_fused_down18"] = 28
    else:
        raise ValueError(f"unknown arm {arm}")
    return expected


def _check_length(task, row):
    expected = {"zh": 52, "en": 64, "logs": 2033, "rewrite": 56, "code": 47,
                "math": 66, "unicode": 61, "story": 222, "long_table": 3829}[task]
    if row["input_length"] != expected:
        raise RuntimeError(f"{task}: expected {expected} input tokens, got {row['input_length']}")


def _trials(request, control, pairs, seed, only_long, custom="onchip"):
    if pairs == -2:
        for case in _profile(request):
            _check_length(case["task"], case["output"])
            arm = custom if case["custom"] else control
            want = _expected(arm, case["output"]["input_length"] == 2033)
            got = {k: n for k, n in case["kernels"].items() if k.startswith("_")}
            if got != want:
                print("unexpected GPU trace", got, "expected", want, flush=True)
                case["valid"] = False
            yield case
    elif pairs <= 0:
        prompts = chat.requests() if pairs == -1 else None
        for case in chat_validation._equivalence(request, prompts):
            _check_length(case["task"], case["native"])
            yield case
    else:
        for i, (key, text) in enumerate(chat.requests()):
            if only_long and key != "logs":
                continue
            case = chat._case(request, key, text, pairs, seed + i, require_exact=True)
            _check_length(key, case["reference"])
            case["stable_positive"] = case.pop("accepted")
            case["meets_60"] = control == "lean_dispatch" and case["stable_positive"] and all(
                case["timing"][field] >= 60 for field in (
                    "median_gain_pct", "median_ratio_gain_pct", "ci_low_pct",
                    "native_first_gain_pct", "custom_first_gain_pct",
                )
            )
            yield case


def _control(args, plan, identity):
    if args.compare:
        loader = {"direct": bench12.load_plan, "reuse": bench16.load_plan,
                  "onchip": plan17.load_plan}[args.compare]
        other, _, *stack = loader(args)
        if args.compare != "direct" and other.attention_storage != plan.attention_storage:
            raise RuntimeError(f"{args.compare} attention storage mismatch")
        if any(getattr(other, k) != getattr(plan, k) for k in ("storage", "checked", "embedding")):
            raise RuntimeError("paired storage mismatch for MLP, head or embedding")
    else:
        ref, _, *stack = qwen.load_model(args)
        other = DecodePlan(ref, "lean_dispatch")
    if stack != identity:
        raise RuntimeError("checkpoint or stack mismatch")
    return other


@torch.inference_mode()
def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("select exactly one visible GPU")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    wide = getattr(args, "wide", False)
    custom = "wide" if wide else "onchip"
    plan, tokenizer, device, metadata, hf = plan17.load_plan(args, wide=wide)
    torch.cuda.synchronize()
    setup_ms = (time.perf_counter() - start) * 1000
    if not plan.prefill.single or plan.checked != 85 or plan.model.config._attn_implementation != "sdpa":
        raise RuntimeError("requires bit-checked single-copy storage and SDPA")
    checked = [(op["kind"], op["checked"]) for op in plan.attention_storage]
    if checked != [("qkv", 3), ("o", 1)] * 28:
        raise RuntimeError("requires bit checks for all attention projections")
    keys = ["CUDA_VISIBLE_DEVICES"]
    if args.backend == "rocm":
        keys = ["ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", *keys]
    masks = {k: hashlib.sha256(os.environ[k].encode()).hexdigest() for k in keys if os.getenv(k)}
    common = dict(
        revision=18 if wide else 17, sources=sources(wide), model=metadata, device=device,
        transformers=hf, kernels=version("kernels"), card=os.getenv("CARD"),
        visible=next(iter(masks.values()), None), visibility_filters=masks,
        graph=False, compile=False, cache="dynamic", precision="bf16", batch=1,
        greedy=True, generation="GenerationMixin._sample", custom=custom, setup_ms=setup_ms,
        embedding=plan.embedding, storage=plan.storage, checked=plan.checked, checked_bytes=plan.checked_bytes,
        long_down=True, long_gate=True, attention_storage=plan.attention_storage,
    )
    if wide:
        from . import attention18, gemm18

        common["tiles"] = dict(long_gate=gemm18.GATE[True], long_down=gemm18.DOWN[True],
                               short_qkv=attention18.TILE, short_down=gemm18.DOWN[False])
    print("loaded", custom, setup_ms, torch.cuda.memory_allocated(), flush=True)
    if args.memory or args.memory_only:
        memory = bench14.sample_memory(plan, tokenizer)
        for trial in memory["trials"]:
            _check_length(trial["task"], trial["row"])
        bench11.save(args.out / f"{args.suite}_{custom}_memory.json", dict(**common, memory=memory))
        print("memory", custom, memory["trials"][-1]["after"], flush=True)
    if args.memory_only:
        return

    other = _control(args, plan, [device, metadata, hf])
    paired = bench12.candidate if args.compare == "direct" else bench14.candidate
    for control, n, k, seed, path in bench14._jobs(args):
        config = _config(plan.model, tokenizer, n)
        report = dict(**common, native=control, new_tokens=n, pairs=k, seed=seed,
                      cases=[], complete=False)
        print("start", path.name, flush=True)

        def request(text, custom, *, inspect=False):
            if custom:
                return bench14.candidate(plan, tokenizer, config, text, inspect=inspect)
            if args.compare:
                return paired(other, tokenizer, config, text, inspect=inspect)
            result = _one(other.model, tokenizer, other, config, text,
                          inspect=inspect, stock=control == "stock")
            (result[0] if inspect else result)["restores"] = 0
            return result

        for case in _trials(request, control, k, seed, args.only_long, custom):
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
    p.add_argument("--wide", action="store_true", help="run the v18 candidate instead of v17")
    group = p.add_mutually_exclusive_group()
    for name in ("direct", "reuse", "onchip"):
        group.add_argument(f"--compare-{name}", action="store_const", dest="compare", const=name)
    p.add_argument("--jobs", nargs="+", help="control,tokens,pairs,seed,label (-2 profile, -1 stock, 0 extra)")
    args = p.parse_args()
    if args.compare == "onchip" and not args.wide:
        p.error("--compare-onchip requires --wide")
    if args.memory_only and (args.jobs or args.compare):
        p.error("--memory-only cannot be combined with --jobs or comparisons")
    if not args.jobs and not args.memory_only:
        args.jobs = (list(_comparison_jobs(args.compare, args.suite, args.wide)) if args.compare else
                     [*bench11.jobs(args.suite), "lean_dispatch,8,-2,0,profile"])
    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    run(args)


if __name__ == "__main__":
    main()
