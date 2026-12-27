"""Offline HIP compilation of v15, including both attention specializations."""
import argparse
import hashlib
from pathlib import Path
import sys

# The offline driver disables GPU visibility before importing Triton or PyTorch.
from results.prefill.hipcheck import GPUTarget, TARGETS, compile_job, triton
from results.register14 import hipcheck as shared

from amd_optimizer import (attention13, attention14, attention15, decode14, gemm14,
                           packed_mlp, qwen_down9, single11)
from amd_optimizer.storage import write_json


def jobs():
    # The rest of the v14 pipeline (including attention decode) is unchanged.
    for job in shared.jobs():
        if not job[0].startswith("attention_mm_"):
            yield job
    for kind, n in (("qkv", sum(attention13.SIZES)), ("o", attention13.SIZES[0])):
        for m in sorted(attention15.SUPPORTED):
            for name, has_side in (("clean", False), ("mixed", True)):
                _, a, b, warps, stages = attention15.config(m, n, has_side)
                yield (
                    f"attention_mm_{kind}_{m}_{name}", attention15.kernel(),
                    dict(X="*bf16", W="*bf16", P="*u32", Signs="*u16", Bad="*i32",
                         BQ="*bf16", BK="*bf16", BV="*bf16", YQ="*bf16", YK="*bf16", YV="*bf16"),
                    dict(M=m, N=n, A=a, B=b, HAS=has_side),
                    dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    digests = {
        mod.__name__: hashlib.sha256(Path(mod.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for mod in (shared, attention13, attention14, attention15, gemm14, decode14,
                    packed_mlp, qwen_down9, single11)
    }
    trials = []
    for arch, wave in TARGETS.items():
        target = GPUTarget("hip", arch, wave)
        for name, kernel, signature, constants, options in jobs():
            print(arch, name, flush=True)
            row = dict(arch=arch, wave_size=wave, op=name, signature=signature,
                       constants=constants, options=options)
            try:
                row.update(compile_job(target, kernel, signature, constants, options))
            except Exception as exc:
                print(exc, file=sys.stderr)
                row.update(success=False, error_type=type(exc).__name__)
            trials.append(row)
    passed = sum(t["success"] for t in trials)
    write_json(args.output, dict(
        mode="offline_hip_compile", component="register15", kernel_executed=False,
        hardware_timings=False, sources_sha256=digests, triton_version=triton.__version__,
        dtype="bf16", passed=passed, total=len(trials), trials=trials,
    ))
    print(f"HIP offline compilation passed {passed}/{len(trials)} stage checks.")
    return int(not trials or passed != len(trials))


if __name__ == "__main__":
    raise SystemExit(main())
