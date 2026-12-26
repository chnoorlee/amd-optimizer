"""Measure the cost of unpacking and compare the fast path with v10."""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from amd_optimizer import chat, packed_bench, qwen
from amd_optimizer.bench11 import candidate, load_plan, save, sources
from amd_optimizer.qwen_bench8 import _config, _one


@torch.inference_mode()
def run(args):
    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    args.out.mkdir(exist_ok=True, parents=True)
    plan, tokenizer, device, metadata, hf = load_plan(args, "fast", long_down=False)
    common = dict(
        model=metadata, device=device, transformers=hf, sources=sources(), graph=False, compile=False,
        checked=plan.checked, checked_bytes=plan.checked_bytes, storage=plan.storage,
        card=os.getenv("CARD"), long_down=False, long_gate=True,
        runner=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    )
    # Same binding and all the same kernels. Only the candidate rebuilds the
    # 84 dense MLP projections per request. Neither arm reports memory here.
    config = _config(plan.model, tokenizer, 1)

    def restore(text, custom, *, inspect=False):
        plan.prefill.single = custom
        return candidate(plan, tokenizer, config, text, inspect=inspect)

    def measure(name, request, n, seed):
        cases = [chat._case(request, key, text, 12, seed + i, require_exact=True)
                 for i, (key, text) in enumerate(chat.requests())]
        save(args.out / f"{name}.json", dict(
            **common, label=name, cases=cases, pairs=12, new_tokens=n, seed=seed
        ))

    measure("restore", restore, 1, 11400)
    plan.prefill.single = False
    other, _, dev, meta, version = qwen.load_model(args)
    if (device, metadata, hf) != (dev, meta, version):
        raise ValueError("checkpoint or device mismatch")
    # Independent models and decode weights. Share only the bit-checked
    # read-only dense MLP inputs to keep the paired test within device memory.
    for left, right in zip(plan.model.model.layers, other.model.layers, strict=True):
        for name in ("gate_proj", "up_proj", "down_proj"):
            weight = getattr(left.mlp, name).weight
            module = getattr(right.mlp, name)
            if not torch.equal(weight.view(torch.int16), module.weight.view(torch.int16)):
                raise ValueError("MLP weight bits differ")
            module.weight = weight
    packed = packed_bench.PackedPlan(other)

    def fast(text, custom, *, inspect=False):
        if custom:
            return candidate(plan, tokenizer, config, text, inspect=inspect)
        result = _one(other, tokenizer, packed, config, text, inspect=inspect)
        (result[0] if inspect else result)["restores"] = 0
        return result

    for n, seed in ((24, 11410), (48, 11420)):
        config = _config(plan.model, tokenizer, n)
        measure(f"fast{n}", fast, n, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("cuda", "rocm"), default="cuda")
    run(parser.parse_args())
