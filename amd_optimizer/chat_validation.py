"""Independent checks for direct Qwen2.5-7B generation, separate from main timings."""

import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path

import torch

from . import chat, qwen
from .qwen_direct import (
    DOWN_VARIANTS, GATEUP_VARIANTS, GEMVS_PER_LAYER, MLP_VARIANTS, NORM7_VARIANTS,
    OUT_VARIANTS, QKV_VARIANTS, build_plan,
)
from .storage import write_json


def source_sha256(package=None):
    """Identify the actual benchmark and operator sources, excluding generated files."""
    root = Path(package) if package is not None else Path(__file__).resolve().parent
    inputs = [
        *root.glob("qwen*.py"),
        *(root / f"{name}.py" for name in ("chat", "chat_validation", "eager", "paired", "bench")),
    ]
    digest = hashlib.sha256()
    for path in sorted(inputs):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"{path.name} {hashlib.sha256(data).hexdigest()}\n".encode())
    return digest.hexdigest()


def extra_prompts():
    yield "rewrite", "把这句话改写成一条给顾客的简短短信。由于暴雨，今天傍晚的快递将延迟到明天上午送达。"
    yield "code", "Write a Python function to find all adjacent equal pairs in a list. Give two tests."
    yield "math", "三个书架共有 86 本书，第二层比第一层多 8 本，第三层是第一层的两倍。请列方程求解。"
    yield "unicode", "Translate into French and Chinese. At 08:30, Zoë bought 2 kg of apples for €4.80. 🍎"
    yield "story", "Write a short adventure about a child who finds a lost key at the library. " * 12
    rows = [
        f"batch-{i:03d} | passed={i % 43} | failed={15 if i == 204 else i % 5}" for i in range(256)
    ]
    yield "long_table", "按失败数量找出最需要检查的批次。列出该批次的通过数和失败数。\n" + "\n".join(
        rows
    )


def _equivalence(run, prompts=None):
    for task, text in (extra_prompts() if prompts is None else prompts):
        native, x = run(text, False, inspect=True)
        custom, y = run(text, True, inspect=True)
        matched = all(native[k] == custom[k] for k in ("ids", "text", "input_length"))
        same_format = x.shape == y.shape and x.dtype == y.dtype
        errors = qwen._errors(y, x, torch.bfloat16) if matched and same_format else None
        hashes = [chat._digest(t) for t in (x, y)]
        exact = bool(
            errors and errors["valid"] and errors["max_abs"] == 0 and hashes[0] == hashes[1]
        )
        print(task, native["input_length"], x.shape, exact, errors, flush=True)
        yield dict(
            task=task,
            prompt=text,
            native=native,
            custom=custom,
            shape=list(x.shape),
            dtype=str(x.dtype),
            logits_sha256=hashes,
            logits=errors,
            exact=exact,
        )


def _profile(run, count, variant):
    from torch.profiler import profile, ProfilerActivity

    _, text = next(chat.requests())
    native = run(text, False)
    for custom in (False, True):
        run(text, custom)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            data = run(text, custom)
        events = {event.key: event.count for event in trace.key_averages()}
        launches = {k: v for k, v in events.items() if "launch" in k.lower() and k.startswith("cu")}
        graph = {k: v for k, v in events.items() if "graph" in k.lower() and k.startswith("cu")}
        keys = ("_norm", "_rotate", "_add_square", "_gemv", "_swiglu", "_qkv", "_gateup", "_norm7",
                "_stream", "_project")
        ours = {k: v for k, v in events.items() if k in keys}
        expected = {"_rotate": 28 * count, "_norm": 57 * count} if custom else {}
        if custom and variant in MLP_VARIANTS:
            expected["_swiglu"] = 28 if variant in GATEUP_VARIANTS else 28 * count
            if variant in GATEUP_VARIANTS:
                expected["_stream" if variant == "stream" else "_gateup"] = 28 * (count - 1)
            if variant in DOWN_VARIANTS:
                expected["_project"] = (2 if variant in OUT_VARIANTS else 1) * 28 * (count - 1)
            if variant in NORM7_VARIANTS:
                expected["_norm"] = 57
                expected["_norm7"] = 57 * (count - 1)
            if variant in GEMVS_PER_LAYER:
                expected["_qkv" if variant in QKV_VARIANTS else "_gemv"] = (
                    28 * (count - 1) * GEMVS_PER_LAYER[variant]
                )
        cuda_events = sum(e.device_type.name == "CUDA" for e in trace.events())
        same = data["ids"] == native["ids"] and data["text"] == native["text"]
        if cuda_events < sum(ours.values()):
            raise RuntimeError("incomplete CUDA profile")
        passed = bool(same and launches and cuda_events and not graph and ours == expected)
        print(custom, launches, graph, ours, passed, flush=True)
        yield dict(
            custom=custom,
            prompt=text,
            request=data,
            launches=launches,
            graph=graph,
            ours=ours,
            cuda_events=cuda_events,
            passed=passed,
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--backend", choices=("cuda", "rocm"), default="rocm")
    parser.add_argument("--mode", choices=("attribution", "equivalence", "profile"), required=True)
    parser.add_argument("--variant", choices=("direct", "lean", *MLP_VARIANTS), default="direct")
    parser.add_argument(
        "--control",
        choices=("lean", "mlp", "lean_dispatch", "qkv", "gateup", "fused", "down", "residual"),
        help="GEMV reference (lean_dispatch for gateup/fused/down/residual/stream, else mlp)",
    )
    parser.add_argument("--new-tokens", type=int, choices=(24, 48), help="attribution only")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()
    if args.control and (args.mode != "attribution" or args.variant not in GEMVS_PER_LAYER):
        parser.error("--control requires GEMV attribution")
    choices = {
        "gateup": ("lean_dispatch", "qkv"),
        "fused": ("lean_dispatch", "qkv", "gateup"),
        "down": ("lean_dispatch", "fused"),
        "residual": ("lean_dispatch", "fused", "down"),
        "stream": ("lean_dispatch", "fused", "residual"),
    }.get(args.variant, ("mlp", "lean", "lean_dispatch"))
    if args.control and args.control not in choices:
        parser.error(f"expected --control in {choices} for {args.variant}")
    if args.out.exists() or (args.mode == "profile" and args.backend != "cuda"):
        parser.error("require new output path and CUDA for the profiler")
    if args.new_tokens is not None and args.mode != "attribution":
        parser.error("--new-tokens requires attribution")
    count = 64 if args.mode == "equivalence" else (args.new_tokens or 24)
    args.prompt_tokens, args.dtype, args.new_tokens = 1, "bf16", count
    model, tokenizer, device, metadata, hf = qwen.load_model(args)
    if model.config._attn_implementation != "sdpa":
        raise ValueError("requires SDPA")
    from transformers import GenerationConfig

    config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        use_cache=True,
        disable_compile=True,
        cache_implementation="dynamic",
        min_new_tokens=count,
        max_new_tokens=count,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id,
    )
    ops = build_plan(model, args.variant)
    baseline = {"lean": "lean_dispatch", "direct": "dispatch", "mlp": "lean"}.get(
        args.variant, args.control or choices[0]
    )
    control = build_plan(model, baseline) if args.mode == "attribution" else None

    def run(text, custom, *, inspect=False):
        if control is not None and not custom:
            return chat._request(model, tokenizer, control, config, text, True, inspect=inspect)
        return chat._request(model, tokenizer, ops, config, text, custom, inspect=inspect)

    report = dict(
        revision=6,
        source_sha256=source_sha256(),
        mode=args.mode,
        model=metadata,
        device=device,
        transformers=hf,
        kernels=version("kernels"),
        graph=False,
        compile=False,
        new_tokens=count,
        cache="dynamic",
        precision="bf16",
        native=baseline if control else "original",
        custom=args.variant,
        cases=[],
        complete=False,
    )
    if control:
        report.update(pairs=12, seed=args.seed)
        trials = (
            chat._case(run, k, t, 12, args.seed + i, require_exact=args.variant in MLP_VARIANTS)
            for i, (k, t) in enumerate(chat.requests())
        )
        key = "accepted"
    elif args.mode == "profile":
        trials, key = _profile(run, count, args.variant), "passed"
    else:
        trials, key = _equivalence(run), "exact"
    for case in trials:
        report["cases"].append(case)
        write_json(args.out, report)
    report["complete"] = True
    report["passed"] = bool(report["cases"]) and all(c[key] for c in report["cases"])
    write_json(args.out, report)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
