"""Paired 7B operator validation with unchanged greedy generation and dynamic KV."""

import argparse
import os
import hashlib
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch

from . import chat, chat_validation, qwen
from .qwen_decode8 import DecodePlan, VARIANTS
from .storage import write_json


def _config(model, tokenizer, n):
    from transformers import GenerationConfig

    return GenerationConfig(
        do_sample=False, num_beams=1, use_cache=True, disable_compile=True,
        cache_implementation="dynamic", min_new_tokens=n, max_new_tokens=n,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=model.generation_config.eos_token_id,
    )


def _one(model, tokenizer, plan, config, text, inspect=False, stock=False):
    before = plan.counts8()
    pre = plan.prefill
    gate, down = (pre.calls, pre.down_calls) if pre else (0, 0)
    result = chat._request(model, tokenizer, plan, config, text, not stock, inspect=inspect)
    row = result[0] if inspect else result
    n = config.max_new_tokens
    got = [x - y for x, y in zip(plan.counts8(), before)]
    features = () if stock else VARIANTS[plan.name]
    steps = max(0, min(128 - row["input_length"], n - 1)) if "short" in features else 0
    if "split" in features:
        steps = max(0, min(4096 - row["input_length"], n - 1))
    expected = [28 * (n - 1) if "kv" in features else 0, 28 * steps,
                *([n if "head" in features else 0] * 2), 28 * steps if "read" in features else 0]
    if got != expected:
        raise RuntimeError(f"unexpected v8 kernel counts {got} vs {expected}")
    row.update(zip(("rope_kv_calls", "gqa_calls", "head_calls", "argmax_calls", "read_calls"), got))
    gate_delta = pre.calls - gate if pre else 0
    down_delta = pre.down_calls - down if pre else 0
    packed = got[2] if hasattr(plan.head, "packed_bytes") else 0
    m = row["input_length"]
    want_gate = 28 if "gate9" in features and m in (52, 64, 2033) else 0
    want_down = want_gate if "down9" in features and (m != 2033 or "force_long" in features) else 0
    expected9 = (want_gate, want_down, n if "packed" in features else 0)
    if (gate_delta, down_delta, packed) != expected9:
        raise RuntimeError("unexpected prefill or LM head counts")
    row.update(prefill_gate_calls=gate_delta, prefill_down_calls=down_delta, packed_calls=packed)
    return result


def _profile(request):
    from torch.profiler import profile, ProfilerActivity

    for task, text in chat.requests():
        if task == "en":
            continue
        reference = request(text, False)
        for custom in (False, True):
            request(text, custom)
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
                row = request(text, custom)
            kernels = Counter()
            micros = Counter()
            runtime = Counter()
            for e in trace.events():
                if e.device_type.name == "CUDA":
                    kernels[e.key] += 1
                    micros[e.key] += e.device_time_total
                elif (e.key.startswith(("cu", "hip"))
                      and ("launch" in e.key.lower() or "graph" in e.key.lower())):
                    runtime[e.key] += 1
            valid = all(row[k] == reference[k] for k in ("ids", "text", "input_length"))
            valid &= bool(kernels) and any("launchkernel" in k.lower() for k in runtime)
            valid &= not any("graph" in k.lower() for k in runtime)
            yield dict(task=task, custom=custom, output=row, kernels=dict(kernels),
                       runtime=dict(runtime), gpu_us=dict(micros), valid=valid)


@torch.inference_mode()
def run(loaded, out, prefix, *jobs, revision=8):
    model, tokenizer, device, metadata, hf = loaded
    if model.config._attn_implementation != "sdpa":
        raise ValueError("requires SDPA")
    plans = {}
    out.mkdir(exist_ok=True, parents=True)

    def get(name):
        if name not in plans:
            plans[name] = DecodePlan(model, name)
        return plans[name]

    for job in jobs:
        name, control, count, pairs, seed, label = job.split(",")
        n, k, seed = int(count), int(pairs), int(seed)
        if (not 1 <= n <= 64 or name == control or k < -2 or (k > 0 and k % 2)
                or (k in (-1, 0)) != (control == "stock")
                or not label.isalnum() or not prefix.isalnum()):
            raise ValueError("invalid paired benchmark job")
        config = _config(model, tokenizer, n)
        plan = get(name)
        other = get(control) if control != "stock" else plan
        path = out / f"{prefix}_{label}.json"
        if path.exists():
            raise FileExistsError(path)
        report = dict(
            revision=revision, source_sha256=chat_validation.source_sha256(),
            model=metadata, device=device, transformers=hf, kernels=version("kernels"),
            card=os.getenv("CARD"),
            visible=hashlib.sha256(os.getenv("CUDA_VISIBLE_DEVICES", "").encode()).hexdigest(),
            graph=False, compile=False, cache="dynamic", precision="bf16", batch=1,
            greedy=True, generation="GenerationMixin._sample", new_tokens=n,
            native=control, custom=name, pairs=k, seed=seed, cases=[], complete=False,
        )
        print("start", prefix, job, flush=True)

        def request(text, custom, *, inspect=False):
            return _one(model, tokenizer, plan if custom else other, config, text,
                        inspect=inspect, stock=not custom and control == "stock")

        if k == -2:
            trials = _profile(request)
        elif k <= 0:
            trials = chat_validation._equivalence(request, chat.requests() if k == -1 else None)
        else:
            trials = (
                chat._case(request, key, text, k, seed + i, require_exact=True)
                for i, (key, text) in enumerate(chat.requests())
            )
        for case in trials:
            if k > 0:
                case["stable_positive"] = case.pop("accepted")
                goal = 60 if revision == 9 else 50
                case[f"meets_{goal}"] = control == "lean_dispatch" and case["stable_positive"] and all(
                    case["timing"][field] >= goal for field in (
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


def main(revision=8):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=["cuda", "rocm"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--jobs", nargs="+", required=True,
                        help="candidate,control,tokens,pairs,seed,label (0 extra, -1 stock, -2 profile)")
    args = parser.parse_args()
    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    with torch.inference_mode():
        run(qwen.load_model(args), args.out, args.prefix, *args.jobs, revision=revision)


if __name__ == "__main__":
    main()
