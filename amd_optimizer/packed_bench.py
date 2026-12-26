"""Losslessly packed MLP trials on a single frozen Qwen2.5-7B model."""

import argparse
import hashlib
import os
import time
from importlib.metadata import version
from pathlib import Path

import torch

from . import chat, chat_validation, packed_mlp, qwen
from .qwen_bench8 import _config, _one, _profile
from .qwen_decode8 import DecodePlan, VARIANTS
from .qwen_direct import _bind_layer
from .storage import write_json


# Keep the same activation math. Revert the two-stage short prefill Down
# after the incremental whole-request trials, despite its CUDA event result.
VARIANTS["compact"] = VARIANTS["gate9"] + ("packed",)
TILES = {"gate": (1, 1, 16), "down": (2, 2, 16)}


class PackedPlan(DecodePlan):
    """Replace only decode projection bindings. Retain original matrices for prefill."""

    def __init__(self, model):
        super().__init__(model, "compact")
        for i, layer in enumerate(model.model.layers):
            mlp = layer.mlp
            if "gate" in TILES:
                self.gateups[i] = packed_mlp.make_gateup(
                    mlp.gate_proj.weight, mlp.up_proj.weight, tile=TILES["gate"]
                )
            if "down" in TILES:
                self.downs[i] = packed_mlp.make_projection(mlp.down_proj.weight, tile=TILES["down"])
            if "out" in TILES:
                self.outs[i] = packed_mlp.make_projection(
                    layer.self_attn.o_proj.weight, tile=TILES["out"]
                )
            fn = _bind_layer(
                layer, i, self.rope.forward, self.norms[2*i][1], self.norms[2*i+1][1],
                self.add_square, self.variant, self.swiglu, (self.gemvs[i],), self.gateups[i],
                self.downs[i], self.outs[i], self._attention, self.prefill,
            )
            self.bindings[i] = layer, fn

    def storage_report(self):
        data = {}
        for name, ops in (("gate", self.gateups), ("down", self.downs), ("out", self.outs)):
            if name in TILES:
                data[name] = dict(tile=TILES[name], extra_bytes=sum(op.packed_bytes for op in ops),
                                  fallback_rows=[int(op.fallback_rows.sum()) for op in ops])
        data["head"] = dict(extra_bytes=self.head.packed_bytes,
                            fallback_rows=int(self.head.fallback_rows.sum()))
        return data


def sources():
    return {
        "base": chat_validation.source_sha256(),
        **{p.name: hashlib.sha256(p.read_bytes()).hexdigest()
           for p in (Path(__file__), Path(packed_mlp.__file__))},
    }


@torch.inference_mode()
def run(loaded, out, prefix, *jobs):
    """Run correctness, paired timings and traces in one model process."""
    model, tokenizer, device, metadata, hf = loaded
    if model.config._attn_implementation != "sdpa":
        raise ValueError("requires SDPA")
    if not prefix.isalnum() or not jobs:
        raise ValueError("invalid prefix or missing jobs")
    torch.cuda.synchronize()
    start = time.perf_counter()
    plan = PackedPlan(model)
    torch.cuda.synchronize()
    setup_ms = (time.perf_counter() - start) * 1000
    storage = plan.storage_report()
    others = {}
    print("plan", prefix, setup_ms, storage, flush=True)
    for job in jobs:
        control, count, pairs, seed, label = job.split(",")
        n, k, seed = int(count), int(pairs), int(seed)
        if (not 1 <= n <= 64 or k < -2 or (k > 0 and k % 2)
                or (k in (-1, 0)) != (control == "stock") or not label.isalnum()
                or control not in ("lean_dispatch", "stock", "full", "compact")):
            raise ValueError("invalid control,tokens,pairs,seed,label")
        path = out / f"{prefix}_{label}.json"
        if path.exists():
            raise FileExistsError(path)
        config = _config(model, tokenizer, n)
        if control != "stock" and control not in others:
            others[control] = DecodePlan(model, control)
        other = others.get(control, plan)
        report = dict(
            revision=10, sources=sources(), model=metadata, device=device,
            transformers=hf, kernels=version("kernels"), card=os.getenv("CARD"),
            visible=hashlib.sha256(os.getenv("CUDA_VISIBLE_DEVICES", "").encode()).hexdigest(),
            graph=False, compile=False, cache="dynamic", precision="bf16", batch=1,
            greedy=True, generation="GenerationMixin._sample", new_tokens=n,
            native=control, custom="packed", pairs=k, seed=seed, cases=[], complete=False,
            setup_ms=setup_ms, storage=storage,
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=["cuda", "rocm"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--jobs", nargs="+", required=True, help="control,tokens,pairs,seed,label")
    args = parser.parse_args()
    args.dtype, args.prompt_tokens, args.new_tokens = "bf16", 4096, 64
    with torch.inference_mode():
        run(qwen.load_model(args), args.out, args.prefix, *args.jobs)


if __name__ == "__main__":
    main()
