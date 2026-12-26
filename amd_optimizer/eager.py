"""Paired end-to-end Qwen2.5 greedy generation, with eager operators only."""

import argparse
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
import random
import statistics
import time

import torch

from . import qwen
from .paired import summarize
from .qwen_ops import QwenOps, VARIANTS
from .storage import write_json


def prompts(tokenizer, length, panel):
    """Fixed-length, synthetic tasks with different content from operator selection."""
    tasks = (
        (
            "Prepare a short briefing about these deliveries.",
            "Order {i}: {a} boxes shipped, {b} returned. ",
            "Which shipments need follow-up and why?",
        ),
        (
            "请分析以下几家门店的销售记录，给店长写一段说明。",
            "门店{i}早班售出{a}杯咖啡，晚班售出{b}杯。",
            "概括各门店的销售差异，并给出建议。",
        ),
        (
            "You maintain a continuous integration service.",
            "Build {i} took {a} minutes with {b} warnings. ",
            "Summarize the data and suggest two practical improvements.",
        ),
    )

    def encode(x):
        return tokenizer.encode(x, add_special_tokens=False)

    results = []
    for index, (intro, template, question) in enumerate(tasks):
        rng = random.Random(2037 + 7 * panel + index)
        end = encode("\n" + question + "\nAnswer:")
        ids = encode(intro + "\n")
        if len(ids) + len(end) + 12 > length:
            raise ValueError("requested prompt is too short")
        i = 0
        while len(ids) + len(end) < length:
            i += 1
            record = encode(template.format(i=i, a=rng.randrange(17, 90), b=rng.randrange(1, 16)))
            if not record:
                raise ValueError("empty tokenized record")
            ids.extend(record)
        results.append(ids[: length - len(end)] + end)
    if len(set(map(tuple, results))) != len(tasks):
        raise ValueError("non-distinct prompts")
    return results


def schedule(pairs, seed):
    """Each of three prompts runs equally often in both execution orders."""
    if pairs < 6 or pairs % 6:
        raise ValueError("pairs must be a positive multiple of 6")
    rng = random.Random(seed)
    orders = []
    for _ in range(pairs // 6):
        part = [(i, name) for i in range(3) for name in ("native", "custom")]
        rng.shuffle(part)
        orders.extend(part)
    return orders


def _time(step, prompt, count, expected):
    # Keep token IDs on the GPU during timing. No host token reads in the loop.
    torch.cuda.synchronize()
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("graph capture is not allowed")
    tokens = []
    start = time.perf_counter()
    scores, cache = step(prompt)
    tokens.append(scores.argmax(-1, keepdim=True))
    torch.cuda.synchronize()
    first = time.perf_counter()
    for _ in range(count - 1):
        scores, cache = step(tokens[-1], cache)
        tokens.append(scores.argmax(-1, keepdim=True))
    torch.cuda.synchronize()
    end = time.perf_counter()
    return dict(
        total_ms=(end - start) * 1000,
        ttft_ms=(first - start) * 1000,
        decode_tokens_s=(count - 1) / (end - first),
        matched=torch.equal(torch.cat(tokens, dim=1), expected),
    )


def _counts(ops):
    return (ops.rope.calls if ops.rope else 0, sum(fn.calls for _, fn in ops.norms))


def _checked_time(step, prompt, count, expected, ops, name):
    before = _counts(ops)
    with ops.activate() if name == "custom" else nullcontext():
        result = _time(step, prompt, count, expected)
    called = [a - b for a, b in zip(_counts(ops), before)]
    target = [count * len(ops.slots), count * len(ops.norms)] if name == "custom" else [0, 0]
    if called != target or not ops.restored():
        raise RuntimeError(f"replacement or restoration failed, calls={called}, expected={target}")
    return dict(**result, rope_calls=called[0], norm_calls=called[1])


def analyze(quality, samples):
    paired = [
        dict(first=s["first"], native=s["native"]["total_ms"], custom=s["custom"]["total_ms"])
        for s in samples
    ]
    result = summarize(paired)
    per_prompt = [
        statistics.median(
            100 * (pair["native"] - pair["custom"]) / pair["native"]
            for pair, s in zip(paired, samples)
            if s["prompt"] == idx
        )
        for idx in range(3)
    ]
    valid = (
        len(quality) == 3
        and all(q["valid"] for q in quality)
        and all(s[name]["matched"] for s in samples for name in ("native", "custom"))
    )
    exact = valid and all(q["logits"]["max_abs"] == 0 for q in quality)
    for name in ("native", "custom"):
        for key in ("ttft_ms", "decode_tokens_s"):
            result[name + "_" + key] = statistics.median(s[name][key] for s in samples)
    return dict(
        timing=result,
        prompt_gain_pct=per_prompt,
        valid=valid,
        exact_logits=exact,
        accepted=valid and result["stable"] and min(per_prompt) > 0,
    )


def _case(model, tokenizer, ops, args, size):
    ids = prompts(tokenizer, size, args.panel)
    inputs = [torch.tensor([x], device="cuda") for x in ids]
    step = qwen._stepper(model)
    quality, references = [], []
    for prompt in inputs:
        expected = qwen._trajectory(step, prompt, args.new_tokens)
        if not torch.isfinite(expected[1]).all().item():
            raise ValueError("non-finite native logits")
        references.append(expected[0])
        with ops.activate():
            quality.append(
                qwen._quality(step, prompt, args.new_tokens, expected, precision=model.dtype)
            )
        del expected
    samples = []
    for name in ("native", "custom"):
        _checked_time(step, inputs[0], args.new_tokens, references[0], ops, name)
    for index, first in schedule(args.pairs, args.seed + size):
        row = dict(prompt=index, first=first)
        for name in ((first, "native") if first == "custom" else (first, "custom")):
            row[name] = _checked_time(
                step, inputs[index], args.new_tokens, references[index], ops, name
            )
        samples.append(row)
    summary = analyze(quality, samples)
    print(size, summary, flush=True)
    return dict(
        length=size,
        input_ids=ids,
        native_ids=[r[0].tolist() for r in references],
        quality=quality,
        samples=samples,
        restored=ops.restored(),
        **summary,
    )


@torch.inference_mode()
def benchmark(args):
    args.prompt_tokens = max(args.lengths)
    model, tokenizer, device, metadata, hf = qwen.load_model(args)
    if getattr(model.config, "_attn_implementation", None) != "sdpa":
        raise RuntimeError("requires SDPA for both paths")
    ops = QwenOps(model, args.variant)
    report = dict(
        mode="qwen2_eager_pairs",
        device=device,
        model=metadata,
        transformers=hf,
        kernels=version("kernels") if ops.rope else None,
        protocol=dict(
            revision=1,
            graph=False,
            compile=False,
            attention="sdpa",
            batch=1,
            cache="dynamic",
            precision=args.dtype,
            variant=args.variant,
            new_tokens=args.new_tokens,
            lengths=args.lengths,
            panel=args.panel,
            seed=args.seed,
            pairs=args.pairs,
            prompts=3,
            warmup=1,
            synchronized_ttft=True,
        ),
        cases=[],
        complete=False,
    )
    for size in args.lengths:
        report["cases"].append(_case(model, tokenizer, ops, args, size))
        write_json(args.out, report)
    report["complete"] = True
    report["all_accepted"] = all(c["accepted"] for c in report["cases"])
    write_json(args.out, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda", "rocm"), default="rocm")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="exact_mean")
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--panel", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.lengths) < 64 or args.new_tokens < 2 or args.panel < 1:
        parser.error("require >=64 prompt tokens, >=2 new tokens and a positive panel")
    if len(set(args.lengths)) != len(args.lengths) or args.pairs < 6 or args.pairs % 6:
        parser.error("require distinct lengths and a positive multiple of six pairs")
    if args.out.exists():
        parser.error("output already exists")
    result = benchmark(args)
    print("All accepted:", result["all_accepted"])
    return int(not result["all_accepted"])


if __name__ == "__main__":
    raise SystemExit(main())
