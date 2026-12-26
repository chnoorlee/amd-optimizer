"""Run a paired inference benchmark on the current ROCm or CUDA device."""

import argparse
import hashlib
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from .bench import device_info, evaluate, profile_native, tune
from .kernels import reference
from .model import AddNorm, SwiGLUBlock, variants
from .storage import write_json


def fingerprint(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def oracle(module, inputs):
    y, residual = reference(*inputs, module.norm.weight, module.norm.eps)
    if isinstance(module, SwiGLUBlock):
        gate, up = module.gate_up(y).chunk(2, dim=-1)
        y = module.down(F.silu(gate) * up)
    return y, residual


def run_case(model, inputs, cfg, protocol, scope, digest, profile):
    methods = variants(model, cfg)
    timings = evaluate(methods, inputs, oracle(model, inputs), protocol)
    record = dict(
        scope=scope,
        rows=inputs[0].shape[0],
        input_sha256=digest,
        config=cfg.key() if cfg else None,
        measurements=timings,
    )
    if profile:
        try:
            record["native_profile"] = profile_native(model, inputs)
        except Exception as exc:
            record["native_profile"] = dict(status=type(exc).__name__)
            print(f"Profiler unavailable: {exc}", file=sys.stderr)
    print(
        scope,
        record["rows"],
        record["config"],
        {k: round(v["median_us"], 3) if v["valid"] else v for k, v in timings.items()},
        "us",
        flush=True,
    )
    return record


def complete(case):
    return all(case["measurements"].get(k, {}).get("valid") for k in ("native", "compile", "fused"))


@torch.inference_mode()
def benchmark(args):
    device = device_info(args.backend)
    print(device, flush=True)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable on the selected device")
    protocol = {k: v for k, v in vars(args).items() if k not in ("out", "backend", "profile")}
    protocol["version"] = 1
    report = dict(mode="benchmark", device=device, protocol=protocol, tuning=[], cases=[])
    # Build weights and both input splits on CPU for identical bits on both backends.
    torch.manual_seed(args.seed)
    operator = AddNorm(args.width).eval().to(dtype=dtype)
    operator.norm.weight.uniform_(0.75, 1.25)
    models = {"operator": operator}
    if args.inner:
        block = SwiGLUBlock(args.width, args.inner).eval().to(dtype=dtype)
        block.norm.weight.copy_(operator.norm.weight)
        models["block"] = block
    weights = {key: fingerprint(model.parameters()) for key, model in models.items()}
    for model in models.values():
        model.cuda()

    # A side stream permits explicit graph capture on both supported runtimes.
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for rows in args.rows:
            generator = torch.Generator().manual_seed(args.seed + rows)

            def draw():
                return tuple(
                    torch.randn(rows, args.width, generator=generator).to(dtype) for _ in range(2)
                )

            tuning, heldout = draw(), draw()
            cfg, history = tune(tuple(t.cuda() for t in tuning), operator.norm, device, protocol)
            history.update(rows=rows, input_sha256=fingerprint(tuning))
            report["tuning"].append(history)
            held_hash = fingerprint(heldout)
            inputs = tuple(t.cuda() for t in heldout)
            for scope, model in models.items():
                digest = hashlib.sha256(
                    (weights[scope] + held_hash + history["input_sha256"]).encode()
                ).hexdigest()
                case = run_case(model, inputs, cfg, protocol, scope, digest, args.profile)
                report["cases"].append(case)
            write_json(args.out, report)
    return all(complete(c) for c in report["cases"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=["cuda", "rocm"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument(
        "--inner", type=int, default=11008, help="SwiGLU hidden dimension, 0 skips block"
    )
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 128, 2048])
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument(
        "--graph", action="store_true", help="time graph replay instead of eager dispatch"
    )
    parser.add_argument("--profile", action="store_true", help="also profile native PyTorch ops")
    args = parser.parse_args()
    if (
        args.inner < 0
        or not 1 <= args.width <= 16384
        or min(*args.rows, args.budget, args.repeats, args.rounds) < 1
        or len(set(args.rows)) != len(args.rows)
    ):
        parser.error("use distinct positive rows, positive counts, width 1..16384 and inner >= 0")
    if not benchmark(args):
        print("Incomplete comparison. Inspect failed methods in the report.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
