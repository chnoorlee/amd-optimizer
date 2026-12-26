"""Compile v12 prefill and embedding kernels for HIP without running a GPU."""
import argparse
import hashlib
from pathlib import Path
import sys

# Disable GPU visibility before importing Triton or PyTorch.
from results.prefill.hipcheck import GPUTarget, TARGETS, compile_job, triton

from amd_optimizer import embed12, gemm12, packed_mlp
from amd_optimizer.storage import write_json


def jobs():
    gate, down = gemm12.kernels()
    # Prefill reads pairs of sign bytes. The embedding kernel reads single bytes.
    for m in sorted(gemm12.SUPPORTED):
        a, b, warps, stages = gemm12.GATE[m == 2033]
        yield (
            f"direct_gate_{m}", gate,
            dict(X="*bf16", W="*bf16", P="*u32", S="*u16", U="*bf16",
                 UP="*u32", US="*u16", Bad="*i32", Y="*bf16"),
            dict(M=m, A=a, B=b),
            dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False),
        )
        a, b, warps, stages = gemm12.DOWN[m == 2033]
        yield (
            f"direct_down_{m}", down,
            dict(X="*bf16", W="*bf16", P="*u32", S="*u16", Bad="*i32", R="*bf16", Y="*bf16"),
            dict(M=m, A=a, B=b), dict(num_warps=warps, num_stages=stages),
        )
    yield (
        "embedding_pack", packed_mlp._kernels()[0],
        dict(W="*bf16", Packed="*u32", Signs="*u8", Invalid="*i32"),
        dict(N=152064, K=3584, S=64), {},
    )
    yield (
        "embedding_lookup", embed12.kernel(),
        dict(Ids="*i64", W="*bf16", P="*u32", Signs="*u8", Bad="*i32", Out="*u16"),
        dict(N=152064), dict(num_warps=1, num_stages=1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    digests = {
        mod.__name__: hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
        for mod in (gemm12, embed12, packed_mlp)
    }
    trials = []
    for arch, wave in TARGETS.items():
        target = GPUTarget("hip", arch, wave)
        for name, kernel, signature, constants, options in jobs():
            print(arch, name, flush=True)
            row = dict(arch=arch, wave_size=wave, op=name, constants=constants, options=options)
            try:
                row.update(compile_job(target, kernel, signature, constants, options))
            except Exception as exc:
                print(exc, file=sys.stderr)
                row.update(success=False, error_type=type(exc).__name__)
            trials.append(row)
    passed = sum(t["success"] for t in trials)
    write_json(args.output, dict(
        mode="offline_hip_compile", component="direct12", kernel_executed=False,
        hardware_timings=False, sources_sha256=digests, triton_version=triton.__version__,
        dtype="bf16", passed=passed, total=len(trials), trials=trials,
    ))
    print(f"HIP offline compilation passed {passed}/{len(trials)} stage checks.")
    return int(not trials or passed != len(trials))


if __name__ == "__main__":
    raise SystemExit(main())
