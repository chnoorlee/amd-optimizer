"""Build HIP code for Qwen2.5 eager and decode operators offline."""

import argparse
import sys
from functools import partial
from pathlib import Path

from .offline import TARGETS
from .qwen_gateup import offline_compile as offline_gateup
from .qwen_residual import offline_compile as offline_residual
from .qwen_stream import offline_compile as offline_stream
from .qwen_norm7 import offline_compile as offline_norm7
from .qwen_gemv import _TILES, offline_compile as offline_gemv
from .qwen_qkv import offline_compile as offline_qkv
from .qwen_swiglu import offline_compile as offline_swiglu
from .qwen_norm import offline_compile
from .qwen_ops import offline_rope
from .qwen_square import offline_compile as offline_square
from .storage import write_json

SHAPES = ((1536, 12, 2), (2048, 16, 2), (3584, 28, 4))


def jobs(target, dtype, include_square=False, include_decode=False, include_fusion=False,
         include_residual=False):
    if include_residual and dtype == "bf16":
        for k in (18944, 3584):
            yield "project", [3584, k], "residual", partial(offline_residual, target, k)
        yield "stream", [18944, 3584], "packed", partial(offline_stream, target)
        yield "gateup", [18944, 3584], "tuned", partial(offline_gateup, target, tuned=True)
    if include_fusion and dtype == "bf16":
        yield "gateup", [18944, 3584], "joint_swiglu", partial(offline_gateup, target)
        yield "norm7", [3584], "ordered", partial(offline_norm7, target)
    if include_decode and dtype == "bf16":
        for n, k in _TILES:
            yield "gemv", [n, k], "ordered", partial(offline_gemv, target, n, k)
        yield "qkv", [3584, 512, 512], "biased", partial(offline_qkv, target)
        for inplace in (False, True):
            key = "decode_inplace" if inplace else "prefill"
            yield "swiglu", [18944], key, partial(offline_swiglu, target, inplace=inplace)
    if include_square and dtype == "bf16":
        yield "add_square", [3584], "bf16_residual", partial(offline_square, target)
    for width, hq, hk in SHAPES:
        yield "rope", [hq, hk, 128], "joint_qk", partial(offline_rope, target, dtype, hq, hk)
        for native_mean in (False, True):
            key = "native_mean" if native_mean else "fused"
            yield "rmsnorm", [width], key, partial(
                offline_compile, target, dtype, width, native_mean
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-square", action="store_true")
    parser.add_argument("--include-decode", action="store_true")
    parser.add_argument("--include-fusion", action="store_true")
    parser.add_argument("--include-residual", action="store_true")
    args = parser.parse_args()
    import triton
    from triton.backends.compiler import GPUTarget

    plan = [
        (arch, dtype, list(jobs(
            GPUTarget("hip", arch, wave), dtype, args.include_square, args.include_decode,
            args.include_fusion, args.include_residual,
        )))
        for arch, wave in TARGETS.items()
        for dtype in ("fp16", "bf16")
    ]
    trials = []
    report = dict(
        mode="offline_hip_suite",
        component="qwen_eager",
        hardware_timings=False,
        kernel_executed=False,
        triton_version=triton.__version__,
        trials=trials,
        total=sum(len(batch) for _, _, batch in plan),
    )
    for arch, dtype, batch in plan:
        for op, shape, key, compile_kernel in batch:
            trial = dict(arch=arch, dtype=dtype, op=op, shape=shape, config=key)
            try:
                kernel = compile_kernel()
                blob = kernel.asm["hsaco"]
                if kernel.metadata.arch != arch or not blob.startswith(b"\x7fELF"):
                    raise ValueError("invalid HIP architecture or code object")
                trial.update(success=True, hsaco_bytes=len(blob))
            except Exception as exc:
                print(arch, dtype, op, shape, key, exc, file=sys.stderr)
                trial.update(success=False, error_type=type(exc).__name__)
            trials.append(trial)
        report["passed"] = sum(t["success"] for t in trials)
        print(arch, dtype, "cumulative", report["passed"], "/", report["total"], flush=True)
        write_json(args.out, report)
    return int(not trials or report["passed"] != report["total"])


if __name__ == "__main__":
    raise SystemExit(main())
