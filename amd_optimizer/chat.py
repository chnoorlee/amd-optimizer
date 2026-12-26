"""Paired Qwen2.5 chat from raw user text through decoded text, without graphs."""

import argparse
from contextlib import nullcontext
import hashlib
from importlib.metadata import version
from pathlib import Path
import random
import time

import torch

from . import qwen
from .eager import _counts
from .paired import summarize
from .qwen_direct import (
    DOWN_VARIANTS, GATEUP_VARIANTS, GEMVS_PER_LAYER, LEAN_VARIANTS, MLP_VARIANTS,
    NORM7_VARIANTS, OUT_VARIANTS, build_plan,
)
from .storage import write_json


def requests():
    yield "zh", "为什么煮好的米饭放凉后会变硬？用通俗的语言解释这个现象，并给一个保存建议。"
    yield "en", (
        "Write a short email to the team announcing that Friday's demo has moved "
        "from 10 am to 2 pm. Ask for feedback on the updated test plan by Thursday."
    )
    lines = [
        f"minute {i}: requests={61 + i % 37}, errors={12 if i == 79 else i % 3}" for i in range(140)
    ]
    yield "logs", "Identify the minute with the highest error count and propose a check.\n" + "\n".join(
        lines
    )


def _calls(ops):
    rope, norm = _counts(ops)
    return (
        rope + getattr(ops, "rope_kv_calls", 0),
        norm,
        getattr(ops, "layer_calls", 0),
        getattr(getattr(ops, "add_square", None), "calls", 0),
        getattr(ops, "decode_calls", 0),
        getattr(getattr(ops, "swiglu", None), "calls", 0)
        + getattr(getattr(ops, "prefill", None), "calls", 0),
        getattr(ops, "gemv_calls", 0),
        getattr(ops, "gateup_calls", 0),
        getattr(ops, "norm7_calls", 0),
        getattr(ops, "down_calls", 0),
        getattr(ops, "out_calls", 0),
    )


def _request(model, tokenizer, ops, config, text, custom, *, inspect=False):
    before = _calls(ops)
    count = config.max_new_tokens
    torch.cuda.synchronize()
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("graph capture forbidden")
    start = time.perf_counter()
    with ops.activate() if custom else nullcontext():
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True
        )
        batch = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to("cuda")
        length = batch["input_ids"].shape[1]
        if length + count > model.config.max_position_embeddings:
            raise ValueError("context length exceeded")
        result = model.generate(
            **batch,
            generation_config=config,
            return_dict_in_generate=inspect,
            output_logits=inspect,
            **(getattr(ops, "generation_kwargs", {}) if custom else {}),
        )
        ids = (result.sequences if inspect else result)[0, length:].tolist()
        response = tokenizer.decode(ids, skip_special_tokens=True)
    torch.cuda.synchronize()
    elapsed = 1000 * (time.perf_counter() - start)
    calls = [a - b for a, b in zip(_calls(ops), before)]
    layers = len(model.model.layers)
    kernels = custom and ops.variant not in ("dispatch", "lean_dispatch")
    joint = custom and ops.variant in GATEUP_VARIANTS
    expected = [
        layers * count if kernels else 0,
        (2 * layers + 1) * count if kernels else 0,
        layers * count if custom and ops.variant != "exact_mean" else 0,
        layers * count if custom and ops.variant == "square" else 0,
        layers * (count - 1) if custom and ops.variant in LEAN_VARIANTS else 0,
        layers * (1 if joint else count) if custom and ops.variant in MLP_VARIANTS else 0,
        layers * (count - 1) * GEMVS_PER_LAYER.get(ops.variant, 0) if custom else 0,
        layers * (count - 1) if joint else 0,
        (2 * layers + 1) * (count - 1) if custom and ops.variant in NORM7_VARIANTS else 0,
        layers * (count - 1) if custom and ops.variant in DOWN_VARIANTS else 0,
        layers * (count - 1) if custom and ops.variant in OUT_VARIANTS else 0,
    ]
    if len(ids) != count or calls != expected or not ops.restored():
        raise RuntimeError(
            f"unexpected generated length or operator execution: {len(ids)}, {calls}"
        )
    row = dict(
        total_ms=elapsed,
        ids=ids,
        text=response,
        input_length=length,
        rope_calls=calls[0],
        norm_calls=calls[1],
        layer_calls=calls[2],
        square_calls=calls[3],
        decode_calls=calls[4],
        swiglu_calls=calls[5],
        gemv_calls=calls[6],
        gateup_calls=calls[7],
        norm7_calls=calls[8],
        down_calls=calls[9],
        out_calls=calls[10],
    )
    if inspect:
        if len(result.logits) != count:
            raise RuntimeError("expected full generation logits")
        return row, torch.cat(result.logits)
    return row


def _digest(logits):
    return hashlib.sha256(logits.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def _case(run, key, prompt, pairs, seed, *, require_exact=False):
    # Separate warmup trajectories collect raw, unprocessed logits. The timed
    # calls return sequences only and are all compared to the native warmup.
    ref, native = run(prompt, False, inspect=True)
    alt, custom = run(prompt, True, inspect=True)
    same = all(alt[k] == ref[k] for k in ("ids", "text", "input_length"))
    same = same and custom.shape == native.shape and custom.dtype == native.dtype
    errors = qwen._errors(custom, native, torch.bfloat16) if same else None
    evidence = {}
    if require_exact:
        hashes = [_digest(t) for t in (native, custom)]
        if not errors or errors.get("max_abs") != 0 or hashes[0] != hashes[1]:
            raise RuntimeError(f"{key}: warmup mismatch before timing: {errors}, {hashes}")
        evidence["logits_sha256"] = hashes
    del native, custom
    orders = ["native", "custom"] * (pairs // 2)
    random.Random(seed).shuffle(orders)
    samples = []
    for first in orders:
        row = dict(first=first)
        for name in (("native", "custom") if first == "native" else ("custom", "native")):
            data = run(prompt, name == "custom")
            data["matched"] = all(data.pop(k) == ref[k] for k in ("ids", "text", "input_length"))
            if require_exact and not data["matched"]:
                raise RuntimeError(f"{key}: output changed during timing ({name})")
            row[name] = data
        samples.append(row)
    timing = summarize(
        [
            dict(first=s["first"], native=s["native"]["total_ms"], custom=s["custom"]["total_ms"])
            for s in samples
        ]
    )
    exact = same and errors["valid"] and errors["max_abs"] == 0
    valid = exact and all(s[n]["matched"] for s in samples for n in ("native", "custom"))
    print(key, ref["input_length"], valid, timing, flush=True)
    return dict(
        task=key,
        prompt=prompt,
        reference=ref,
        replacement=alt,
        logits=errors,
        samples=samples,
        timing=timing,
        valid=valid,
        accepted=valid and timing["stable"],
        **evidence,
    )


@torch.inference_mode()
def benchmark(args):
    args.prompt_tokens, args.dtype = 1, "bf16"  # Check the actual rendered length in _request.
    model, tokenizer, device, metadata, hf = qwen.load_model(args)
    from transformers import GenerationConfig

    if model.config._attn_implementation != "sdpa":
        raise RuntimeError("requires SDPA")
    ops = build_plan(model, args.variant)
    config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        use_cache=True,
        disable_compile=True,
        cache_implementation="dynamic",
        min_new_tokens=args.new_tokens,
        max_new_tokens=args.new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id,
    )
    report = dict(
        mode="qwen2_chat_pairs",
        device=device,
        model=metadata,
        transformers=hf,
        kernels=version("kernels"),
        protocol=dict(
            revision=6,
            backend="model.generate",
            variant=args.variant,
            precision="bf16",
            batch=1,
            cache="dynamic",
            attention="sdpa",
            graph=False,
            compile=False,
            pairs=args.pairs,
            seed=args.seed,
            new_tokens=args.new_tokens,
            warmup=1,
            include_patch=True,
            include_text=True,
            greedy=True,
        ),
        cases=[],
        complete=False,
    )

    def run(*a, **kw):
        return _request(model, tokenizer, ops, config, *a, **kw)

    for index, (key, prompt) in enumerate(requests()):
        report["cases"].append(
            _case(
                run,
                key,
                prompt,
                args.pairs,
                args.seed + index,
                require_exact=args.variant in MLP_VARIANTS,
            )
        )
        write_json(args.out, report)
    report["complete"] = True
    report["all_accepted"] = all(c["accepted"] for c in report["cases"])
    write_json(args.out, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda", "rocm"), default="rocm")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument(
        "--variant",
        choices=("exact_mean", "direct", "dispatch", "square", *LEAN_VARIANTS),
        default="exact_mean",
    )
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--new-tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=842)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.pairs < 10 or args.pairs % 2 or args.new_tokens < 2 or args.out.exists():
        parser.error("expected >=10 even pairs, >=2 new tokens and a new output path")
    report = benchmark(args)
    return int(not report["all_accepted"])


if __name__ == "__main__":
    raise SystemExit(main())
