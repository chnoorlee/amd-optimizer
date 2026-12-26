"""Cross-compile every proposed configuration for representative Qwen shapes."""

import argparse
import sys
from functools import partial
from pathlib import Path

from .offline import TARGETS
from .storage import write_json

COMPONENTS = ("gemm", "attention", "softmax", "extra_projections")


def jobs(target, dtype, component):
    wave = target.warp_size
    if component in ("gemm", "extra_projections"):
        from . import gemm

        shapes = [(1, 1536, 8960), (128, 1536, 8960)]
        if component == "extra_projections":
            shapes = [(512, 1536, 8960), (2048, 1536, 8960), (1, 2048, 11008), (128, 2048, 11008)]
        for m, width, inner in shapes:
            for n, k, gated in ((2 * inner, width, True), (width, inner, False)):
                for cfg in gemm.candidates(m, n, k, "rocm", wave, gated):
                    label = "gate_up_swiglu" if gated else "down"
                    yield label, [m, n, k], cfg.key(), partial(
                        gemm.offline_compile, target, dtype, m, n, k, cfg, gated
                    )
    elif component == "softmax":
        from . import softmax

        for width in (1536, 4093, 16384):
            for cfg in softmax.candidates(width, "rocm", wave):
                yield "softmax", [width], cfg.key(), partial(
                    softmax.offline_compile, target, dtype, width, cfg
                )
    else:
        from . import attention

        for q, kv in ((1, 2048), (128, 128)):
            for cfg in attention.candidates(q, kv, 128, "rocm", wave):
                yield "causal", [q, kv, 128], cfg.key(), partial(
                    attention.offline_compile, target, dtype, q, kv, 128, cfg
                )
        yield "rope", [128], "rotate_half", partial(attention.offline_rope, target, dtype, 128)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--component", choices=COMPONENTS, required=True)
    parser.add_argument("--arch", choices=tuple(TARGETS))
    parser.add_argument("--dtype", choices=("fp16", "bf16"))
    args = parser.parse_args()
    import triton
    from triton.backends.compiler import GPUTarget

    trials = []
    report = dict(
        mode="offline_hip_suite",
        component=args.component,
        hardware_timings=False,
        kernel_executed=False,
        triton_version=triton.__version__,
        trials=trials,
    )
    for arch in ([args.arch] if args.arch else TARGETS):
        target = GPUTarget("hip", arch, TARGETS[arch])
        for dtype in ([args.dtype] if args.dtype else ("fp16", "bf16")):
            for name, shape, key, compile_kernel in jobs(target, dtype, args.component):
                trial = dict(arch=arch, dtype=dtype, op=name, shape=shape, config=key)
                try:
                    compiled = compile_kernel()
                    binary = compiled.asm["hsaco"]
                    if compiled.metadata.arch != arch or not binary.startswith(b"\x7fELF"):
                        raise ValueError("Unexpected target or code object")
                    trial.update(success=True, hsaco_bytes=len(binary))
                except Exception as exc:
                    print(arch, dtype, name, key, exc, file=sys.stderr)
                    trial.update(success=False, error_type=type(exc).__name__)
                trials.append(trial)
            report.update(passed=sum(t["success"] for t in trials), total=len(trials))
            print(arch, dtype, "cumulative", report["passed"], "/", len(trials), flush=True)
            write_json(args.out, report)
    return int(not trials or report["passed"] != len(trials))


if __name__ == "__main__":
    raise SystemExit(main())
