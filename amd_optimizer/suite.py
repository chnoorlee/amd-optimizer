"""Calibrate and retest attention, softmax, the down projection and a SwiGLU block."""

import argparse
import hashlib
import sys
from pathlib import Path

import torch
from torch import nn

from . import attention
from .__main__ import fingerprint, oracle
from .api import alternatives
from .bench import device_info, evaluate
from .layers import CausalAttention
from .model import SwiGLUBlock
from .projections import choose
from .storage import write_json


def make_data(p, scope, rows, dtype):
    """Portable CPU inputs for exact cross-device matching."""
    g = torch.Generator().manual_seed(p["seed"] + rows)

    def draw(*shape):
        return torch.randn(*shape, generator=g).to(dtype)

    def split():
        if scope == "softmax":
            return (draw(rows, p["width"]),)
        if scope == "attention":
            nk = p["context"] if rows == 1 else rows
            kv_shape = (1, p["kv_heads"], nk, p["head_dim"])
            return draw(1, p["heads"], rows, p["head_dim"]), draw(*kv_shape), draw(*kv_shape)
        if scope == "block":
            return draw(rows, p["width"]), draw(rows, p["width"])
        return (draw(rows, p["inner"]),)

    return split(), split()


def run_case(model, weight_sha, device, p, scope, rows, dtype):
    calibration, test = make_data(p, scope, rows, dtype)
    digest = hashlib.sha256(
        (weight_sha + fingerprint(calibration) + fingerprint(test)).encode()
    ).hexdigest()
    args = tuple(t.cuda() for t in calibration)
    methods, configs, history = alternatives(model, args, device, p)
    calibration_results = evaluate(methods, args, model(*args), p)
    selected = choose(calibration_results, p["min_gain"])
    heldout = tuple(t.cuda() for t in test)
    if scope == "attention":
        expected = attention.reference(*heldout)
    elif scope == "softmax":
        expected = heldout[0].float().softmax(dim=-1).to(dtype)
    elif scope == "block":
        expected = oracle(model, heldout)
    else:
        expected = model(*heldout)
    records = evaluate(methods, heldout, expected, p)
    print(
        scope,
        rows,
        selected,
        {
            name: round(record["median_us"], 3) if record["valid"] else record
            for name, record in records.items()
        },
        flush=True,
    )
    return dict(
        scope=scope,
        rows=rows,
        input_sha256=digest,
        configs=configs,
        history=history,
        calibration=calibration_results,
        selected=selected,
        measurements=records,
    )


def complete(case):
    names = {"native", "compile"}
    if case["scope"] == "block":
        names.update(("fused", "pair", "combined"))
    else:
        names.add("triton")
    return (
        bool(case["configs"])
        and all(case["configs"].values())
        and all(
            case[phase].get(k, {}).get("valid") is True
            for phase in ("calibration", "measurements")
            for k in names
        )
    )


@torch.inference_mode()
def benchmark(args):
    device = device_info(args.backend)
    print(device, flush=True)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable on selected GPU")
    p = {k: v for k, v in vars(args).items() if k not in ("out", "backend")}
    p["version"] = 3
    run = dict(mode="kernel_suite", device=device, protocol=p, cases=[])
    torch.manual_seed(p["seed"])
    block = SwiGLUBlock(p["width"], p["inner"]).eval().to(dtype=dtype)
    block.norm.weight.uniform_(0.75, 1.25)
    models = dict(
        down=block.down,
        block=block,
        attention=CausalAttention().eval(),
        softmax=nn.Softmax(-1).eval(),
    )
    weights = {scope: fingerprint(m.parameters()) for scope, m in models.items()}
    block.cuda()
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for rows in p["rows"]:
            for scope, model in models.items():
                case = run_case(model, weights[scope], device, p, scope, rows, dtype)
                run["cases"].append(case)
                write_json(args.out, run)
    return all(complete(case) for case in run["cases"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("rocm", "cuda"), default="rocm")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--min-gain", type=float, default=0.03)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 128, 2048])
    parser.add_argument("--head-dim", type=int, choices=(16, 32, 64, 128), default=128)
    for name, value in dict(
        width=1536, inner=8960, heads=12, kv_heads=2, context=2048, repeats=10, rounds=9, budget=5
    ).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    args = parser.parse_args()
    if (
        min(
            *args.rows,
            args.width,
            args.inner,
            args.heads,
            args.kv_heads,
            args.context,
            args.repeats,
            args.rounds,
            args.budget,
        )
        < 1
        or len(set(args.rows)) != len(args.rows)
        or args.width > 16384
        or args.heads % args.kv_heads
        or not 0 <= args.min_gain < 1
    ):
        parser.error(
            "need distinct positive rows, positive dimensions and counts, width <=16384, "
            "heads divisible by kv-heads and 0 <= min-gain < 1"
        )
    if not benchmark(args):
        print("Missing or incorrect candidate. Inspect the retained JSON.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
