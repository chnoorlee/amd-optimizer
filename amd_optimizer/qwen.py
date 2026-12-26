"""Offline Hugging Face Qwen2.5 inference with reversible SwiGLU replacements."""

import argparse
import hashlib
import inspect
import json
import os
import random
import statistics
import time
import weakref
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .bench import device_info
from .storage import write_json

QUESTIONS = (
    ("Which number is even? A. 17 B. 24", "B"),
    ("Which city is in Japan? A. Tokyo B. Paris", "A"),
    ("Which is larger? A. 81 B. 18", "A"),
    ("What is 9 minus 3? A. 5 B. 6", "B"),
    ("Which word is a color? A. Blue B. Boat", "A"),
    ("Which is a mammal? A. Shark B. Dolphin", "B"),
)


def packed_linear(x, packed, down):
    gate, up = F.linear(x, packed).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, down)


class PackedMLP(nn.Module):
    """Frozen gate/up snapshot plus shared down projection. Inference only."""

    def __init__(self, mlp):
        super().__init__()
        if mlp.config.hidden_act != "silu" or any(
            mod.training or mod._forward_hooks or mod._forward_pre_hooks for mod in mlp.modules()
        ):
            raise ValueError("requires eval-mode SiLU MLP without hooks")
        layers = mlp.gate_proj, mlp.up_proj, mlp.down_proj
        if any(type(w) is not nn.Linear or w.bias is not None for w in layers):
            raise ValueError("requires three unmodified, bias-free linear projections")
        gate, up, down = (w.weight for w in layers)
        if gate.shape != up.shape or down.shape != gate.T.shape:
            raise ValueError("unexpected Qwen projection dimensions")
        self.register_buffer("packed", torch.cat((gate.detach(), up.detach())))
        self.register_buffer("down", down.detach())
        self.source = weakref.ref(mlp)
        self.plans = {}
        self.decode_only = False
        self.eval()

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("packed MLP requires inference mode")
        key = (tuple(x.shape), x.device, x.dtype)
        if self.decode_only and (x.numel() != x.shape[-1] or key not in self.plans):
            # The context manager keeps the unmodified MLP alive.
            return self.source()(x)
        run = self.plans.get(key, packed_linear)
        return run(x, self.packed, self.down)


def pack(model):
    """Pack a trusted, unmodified Hugging Face Qwen2 model once, before timing."""
    if model.training or model.config.model_type != "qwen2":
        raise ValueError("expected an eval-mode Qwen2 model")
    return [PackedMLP(layer.mlp) for layer in model.model.layers]


def _check_sources(model, blocks):
    layers = model.model.layers
    if len(blocks) != len(layers):
        raise ValueError("expected one packed MLP per decoder layer")
    if model.training or any(
        block.source() is not layer.mlp for block, layer in zip(blocks, layers)
    ):
        raise ValueError("packed MLPs must match this eval-mode model in layer order")


@torch.inference_mode()
def share_gate_up_weights(model, blocks):
    """Rebind native gates to frozen packed storage. Reload to undo this change.

    Use only on a freshly loaded model dedicated to single-device inference.
    This invalidates optimizers and external references to the old Parameters.
    """
    _check_sources(model, blocks)
    staged = []
    for layer, block in zip(model.model.layers, blocks):
        mlp = layer.mlp
        gate, up = block.packed.chunk(2, dim=0)
        for projection, view in ((mlp.gate_proj, gate), (mlp.up_proj, up)):
            weight = projection.weight
            if (
                weight.dtype != view.dtype
                or weight.device != view.device
                or not view.is_contiguous()
                or not torch.equal(weight, view)
            ):
                raise ValueError("packed weights must match the original gate/up weights")
            staged.append((projection, nn.Parameter(view, requires_grad=False)))
    for projection, parameter in staged:
        projection.weight = parameter


@contextmanager
def using_mlps(model, blocks, plans=None, *, decode_only=False):
    """Temporarily install packed projections on this model for one caller."""
    _check_sources(model, blocks)
    layers = model.model.layers
    originals = [
        (layer.mlp, block.plans, block.decode_only) for layer, block in zip(layers, blocks)
    ]
    try:
        for layer, block in zip(layers, blocks):
            block.plans = plans or {}
            block.decode_only = decode_only
            layer.mlp = block
        yield model
    finally:
        for layer, block, original in zip(layers, blocks, originals):
            layer.mlp, block.plans, block.decode_only = original


def _digest(files):
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.name.encode() + b"\0")
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            while data := stream.read(8 << 20):
                digest.update(data)
    return digest.hexdigest()


def _weight_digest(directory):
    """Hash the exact standard Hugging Face checkpoint, including shard selection."""
    single = directory / "model.safetensors"
    index = directory / "model.safetensors.index.json"
    if (directory / "adapter_config.json").exists() or single.is_file() == index.is_file():
        raise ValueError("expected one unambiguous Qwen2 checkpoint without adapters")
    if single.is_file():
        # Keep the original single-file identity for existing benchmark baselines.
        return _digest([single])
    data = json.loads(index.read_text(encoding="utf-8"))
    weights = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weights, dict) or not weights:
        raise ValueError("invalid safetensors weight map")
    shards = set()
    for name in weights.values():
        if (
            not isinstance(name, str)
            or not name.endswith(".safetensors")
            or any(c in name for c in ("/", "\\", ":"))
            or not (directory / name).is_file()
        ):
            raise ValueError("expected existing top-level safetensors shards")
        shards.add(directory / name)
    return _digest([index, *shards])


def _stepper(model):
    # HF renamed past_key_values to cache. Select the explicit parameter once.
    key = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"

    def step(x, cache=None):
        out = model(input_ids=x, use_cache=True, logits_to_keep=1, **{key: cache})
        updated = getattr(out, key)
        if updated is None:
            raise RuntimeError("Qwen did not return a KV cache")
        return out.logits[:, -1], updated

    return step


def _trajectory(step, prompt, count, forced=None):
    """Collect full logits only for quality checks outside the timed loop."""
    x, cache = prompt, None
    tokens, scores = [], []
    for index in range(count):
        logits, cache = step(x, cache)
        token = logits.argmax(-1, keepdim=True)
        tokens.append(token)
        scores.append(logits)
        x = token if forced is None else forced[:, index : index + 1]
    return torch.cat(tokens, dim=1), torch.cat(scores)


@torch.inference_mode()
def calibrate(model, blocks, prompt, device, protocol):
    """Calibrate prefill and decode on real first-layer activations."""
    from .projections import select_pair

    captured = []
    handle = model.model.layers[0].mlp.register_forward_pre_hook(
        lambda module, inputs: captured.append(inputs[0].detach().clone())
    )
    try:
        _trajectory(_stepper(model), prompt, 2)
    finally:
        handle.remove()
    if len(captured) != 2:
        raise RuntimeError("expected one prefill and one decode activation")
    plans, history = {}, {}
    for stage, x in zip(("prefill", "decode"), captured):
        plan, record = select_pair(x, blocks[0].packed, blocks[0].down, device, protocol)
        plans[(tuple(x.shape), x.device, x.dtype)] = plan
        history[stage] = record
    return plans, history


def _errors(logits, reference, precision=None):
    if not torch.isfinite(logits).all().item() or not torch.isfinite(reference).all().item():
        return {"valid": False, "reason": "nonfinite logits"}
    delta = logits.float() - reference.float()
    relative = (delta.norm(dim=-1) / reference.float().norm(dim=-1).clamp_min(1e-12)).max().item()
    peak = (delta.abs().amax(-1) / reference.float().abs().amax(-1).clamp_min(1e-12)).max().item()
    limit = 0.016 if (precision or logits.dtype) == torch.bfloat16 else 0.002
    return {
        "valid": relative <= limit and peak <= 2 * limit,
        "max_relative_l2": relative,
        "max_peak_ratio": peak,
        "max_abs": delta.abs().max().item(),
    }


def _quality(step, prompt, count, baseline, questions=None, choices=None, *, precision=None):
    tokens, scores = _trajectory(step, prompt, count)
    ref_ids, ref_scores = baseline
    agreement = tokens.eq(ref_ids).sum().item()
    if agreement != count:
        # Never compare logits conditioned on different continuations.
        _, scores = _trajectory(step, prompt, count, forced=ref_ids)
    errors = _errors(scores, ref_scores, precision)
    result = dict(
        valid=errors["valid"] and agreement == count,
        logits=errors,
        greedy_ids=tokens[0].tolist(),
        greedy_matches=agreement,
        greedy_agreement=agreement / count,
    )
    if questions is not None:
        task_logits = torch.cat([step(q)[0] for q in questions])
        predictions = ["AB"[i] for i in task_logits[:, choices].argmax(-1).tolist()]
        correct = sum(pred == gold for pred, (_, gold) in zip(predictions, QUESTIONS))
        task_finite = torch.isfinite(task_logits).all().item()
        result.update(
            valid=result["valid"] and task_finite,
            task_finite=task_finite,
            predictions=predictions,
            correct=correct,
            accuracy=correct / len(questions),
        )
    return result


def _deployment(results, min_gain=0.03):
    """Retrospective recommendation only. No speed claim for invalid methods."""
    eligible = [
        name
        for name, rec in results.items()
        if rec["calibration_quality"]["valid"] and rec["quality"]["valid"]
    ]
    if "native" not in eligible:
        return dict(selected=None, reason="invalid_native_reference")
    latency = {name: results[name]["median"]["total_ms"] for name in eligible}
    best = min(latency, key=latency.get)
    selected = best if latency[best] < latency["native"] * (1 - min_gain) else "native"
    return dict(
        selected=selected,
        eligible=eligible,
        min_gain=min_gain,
        metric="median_total_ms",
        retrospective=True,
    )


def _time(step, prompt, count):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    start = time.perf_counter()
    logits, cache = step(prompt)
    token = logits.argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    first = time.perf_counter()
    for _ in range(count - 1):
        logits, cache = step(token, cache)
        token = logits.argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    end = time.perf_counter()
    peak = torch.cuda.max_memory_allocated()
    return dict(
        ttft_ms=1000 * (first - start),
        decode_tokens_s=(count - 1) / (end - first),
        total_ms=1000 * (end - start),
        peak_allocated_bytes=peak,
        extra_peak_bytes=peak - resident,
    )


def _inputs(tokenizer, length):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def prompt(context, question):
        passage = encode(context)
        end = encode("\n" + question + "\nAnswer:")
        if not passage or len(end) >= length:
            raise ValueError("increase --prompt-tokens to fit the question")
        prefix = (passage * (1 + length // len(passage)))[: length - len(end)]
        return prefix + end

    tune = prompt("A train travels from London to Paris by rail. ", "Where is the train going?")
    guard = prompt("A flock of birds flies south for the winter. ", "What do the birds do?")
    test = prompt("A river runs from the mountains to the sea. ", "Describe the river in detail.")
    questions = [prompt("Choose the correct option. Answer with A or B. ", q) for q, _ in QUESTIONS]
    labels = [encode(s) for s in ("A", "B")]
    if any(len(ids) != 1 for ids in labels) or labels[0] == labels[1]:
        raise ValueError("requires distinct single-token A and B labels")
    prompts = (tune, guard, test, *questions)
    if len(set(map(tuple, prompts))) != len(prompts):
        raise ValueError("requires distinct prompts after tokenization")
    tune, guard, test, *questions = [torch.tensor([ids], device="cuda") for ids in prompts]
    return tune, guard, test, questions, [ids[0] for ids in labels]


@torch.inference_mode()
def load_model(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import transformers
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    device = device_info(args.backend)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable")
    weight_digest = _weight_digest(args.model)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False
    )
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen2" or "quantization_config" in config:
        raise ValueError("expected a full precision Qwen2-family checkpoint")
    model, loading = Qwen2ForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        use_safetensors=True,
        dtype=dtype,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    for field in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs"):
        if loading.get(field):
            raise ValueError(f"checkpoint has {field}: {loading[field]}")
    model.eval().cuda()
    if any(p.dtype != dtype for p in model.parameters()):
        raise ValueError("unexpected model precision")
    if args.prompt_tokens + args.new_tokens > model.config.max_position_embeddings:
        raise ValueError("prompt and generation exceed model context")
    return (
        model,
        tokenizer,
        device,
        dict(
            architecture=type(model).__name__,
            layers=len(model.model.layers),
            hidden=model.config.hidden_size,
            inner=model.config.intermediate_size,
            weights_sha256=weight_digest,
            config_sha256=_digest([args.model / "config.json"]),
        ),
        transformers.__version__,
    )


@torch.inference_mode()
def benchmark(args):
    model, tokenizer, device, metadata, version = load_model(args)
    calibration, guard, prompt, questions, choices = _inputs(tokenizer, args.prompt_tokens)
    protocol = dict(
        version=2,
        dtype=args.dtype,
        prompt_tokens=args.prompt_tokens,
        new_tokens=args.new_tokens,
        rounds=args.rounds,
        seed=args.seed,
        attention="sdpa",
        warmup=1,
        batch_size=1,
        tuning=dict(budget=args.budget, repeats=10, rounds=7, graph=False, seed=args.seed),
        questions=QUESTIONS,
        choices=choices,
        token_ids=[t[0].tolist() for t in (calibration, guard, prompt, *questions)],
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    blocks = pack(model)
    share_gate_up_weights(model, blocks)
    torch.cuda.synchronize()
    memory = dict(
        before_pack_bytes=before,
        packing_peak_bytes=torch.cuda.max_memory_allocated(),
        shared_resident_bytes=torch.cuda.memory_allocated(),
        avoided_copy_bytes=sum(b.packed.nbytes for b in blocks),
    )
    plans, history = calibrate(model, blocks, calibration, device, protocol["tuning"])
    step = _stepper(model)
    guard_baseline = _trajectory(step, guard, args.new_tokens)
    baseline = _trajectory(step, prompt, args.new_tokens)
    reference_ids = dict(
        calibration_quality=guard_baseline[0][0].tolist(), quality=baseline[0][0].tolist()
    )
    results = {}
    methods = {"native": None, "packed": {}, "tuned": plans, "decode_only": plans}

    @contextmanager
    def activate(name):
        if name == "native":
            yield
        else:
            with using_mlps(model, blocks, methods[name], decode_only=name == "decode_only"):
                yield

    for name in methods:
        with activate(name):
            guard_quality = _quality(
                step, guard, args.new_tokens, guard_baseline, precision=model.dtype
            )
            quality = _quality(
                step, prompt, args.new_tokens, baseline, questions, choices, precision=model.dtype
            )
            results[name] = dict(calibration_quality=guard_quality, quality=quality, samples=[])
            if quality["predictions"] != results["native"]["quality"]["predictions"]:
                quality["valid"] = False
            print(
                name,
                "guard",
                guard_quality["valid"],
                "valid",
                quality["valid"],
                "accuracy",
                quality["accuracy"],
                flush=True,
            )
            _time(step, prompt, args.new_tokens)
    del baseline, guard_baseline
    order, orders = list(methods), []
    rng = random.Random(args.seed)
    for _ in range(args.rounds):
        rng.shuffle(order)
        orders.append(order.copy())
        for name in order:
            with activate(name):
                sample = _time(step, prompt, args.new_tokens)
                results[name]["samples"].append(sample)
    for name, record in results.items():
        samples = record["samples"]
        record["median"] = {key: statistics.median(s[key] for s in samples) for key in samples[0]}
        print(name, record["median"], flush=True)
    return dict(
        mode="qwen2_generation",
        device=device,
        transformers=version,
        model=dict(**metadata, memory=memory),
        protocol=protocol,
        calibration=history,
        reference_ids=reference_ids,
        orders=orders,
        results=results,
        deployment=_deployment(results),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--backend", choices=("rocm", "cuda"), default="rocm")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    if not args.model.is_dir() or min(args.rounds, args.budget) < 1:
        parser.error("provide a local model directory and positive rounds/budget")
    if args.prompt_tokens < 32 or args.new_tokens < 2:
        parser.error("require at least 32 prompt and 2 generated tokens")
    report = benchmark(args)
    write_json(args.out, report)
    print("Deployment:", report["deployment"])
    return int(report["deployment"]["selected"] is None)


if __name__ == "__main__":
    raise SystemExit(main())
