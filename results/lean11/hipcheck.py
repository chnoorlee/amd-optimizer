"""Compile v11 kernels for HIP without loading a model or launching on a GPU."""
import argparse
import hashlib
from pathlib import Path
import sys

# This module disables GPU visibility before importing Triton.
from results.prefill.hipcheck import GPUTarget, TARGETS, compile_job, triton

from amd_optimizer import long_down11, long_gate11, single11
from amd_optimizer.storage import write_json


def jobs():
    a, b, warps, stages, group = long_gate11.TILE
    yield (
        "long_gate", long_gate11.kernel(), dict.fromkeys(("X", "Gate", "Up", "Y"), "*bf16"),
        dict(A=a, B=b, G=group, M=2033),
        dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False),
    )
    a, b, group, warps, stages = long_down11.TILE
    yield (
        "long_down", long_down11.kernel(), dict.fromkeys(("X", "W", "R", "Y"), "*bf16"),
        dict(A=a, B=b, G=group), dict(num_warps=warps, num_stages=stages),
    )
    gate, down, head, restore = single11.kernels()
    for kind, ((n, k), _, lanes, rows, warps, unroll) in single11._LAYOUT.items():
        # Each matrix shape needs a separate specialization of the restore kernel.
        yield (
            f"restore_{kind}", restore,
            dict(W="*bf16", P="*u32", Signs="*u8", Bad="*i32", Out="*u16"),
            dict(N=n, K=k, S=lanes, T=256), dict(num_warps=4),
        )
        options = dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)
        if kind == "gate":
            yield (
                "sparse_gate", gate,
                dict(X="*bf16", G="*bf16", P="*u32", Signs="*u8", Up="*bf16",
                     UP="*u32", USigns="*u8", Bad="*i32", Y="*bf16"),
                dict(BM=rows, U=unroll), options,
            )
        elif kind == "down":
            yield (
                "sparse_down", down,
                dict(X="*bf16", W="*bf16", P="*u32", Signs="*u8", Bad="*i32",
                     R="*bf16", Y="*bf16"),
                dict(K=k, S=lanes, BM=rows, U=unroll), options,
            )
        elif kind == "head":
            yield (
                "sparse_head", head,
                dict(X="*bf16", W="*bf16", P="*u32", Signs="*u8", Bad="*i32",
                     Seen="*i1", Y="*bf16", Partial="*i32"),
                dict(N=n, B=rows, U=unroll, EOS0=151645, EOS1=151643), options,
            )
        else:
            raise ValueError(f"unexpected projection {kind}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    digests = {
        mod.__name__: hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
        for mod in (long_down11, long_gate11, single11)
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
        mode="offline_hip_compile", component="lean11", kernel_executed=False,
        hardware_timings=False, sources_sha256=digests, triton_version=triton.__version__,
        dtype="bf16", passed=passed, total=len(trials), trials=trials,
    ))
    print(f"HIP offline compilation passed {passed}/{len(trials)} stage checks.")
    return int(not trials or passed != len(trials))


if __name__ == "__main__":
    raise SystemExit(main())
