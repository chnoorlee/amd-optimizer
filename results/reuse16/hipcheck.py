"""Compile v16 for HIP with GPU visibility disabled. No device code is run."""
import argparse
import hashlib
from pathlib import Path
import sys

# Import the offline driver before anything else can initialize a GPU.
from results.prefill.hipcheck import GPUTarget, TARGETS, compile_job, triton
from results.register15 import hipcheck as previous

from amd_optimizer import gemm16
from amd_optimizer.storage import write_json


def jobs():
    for job in previous.jobs():
        if job[0] in ("mma_gate_2033", "mma_down_2033"):
            continue
        if job[0].startswith(("mma_gate_", "mma_down_")):
            gate = job[0].startswith("mma_gate_")
            a, b, warps, stages = gemm16.SHORT_GATE if gate else gemm16.SHORT_DOWN
            job[3].update(A=a, B=b)
            job[4].update(num_warps=warps, num_stages=stages)
        yield job
    stage, gate, down = gemm16.kernels()
    for kind, chunk in (("gate", gemm16.GATE_CHUNK), ("down", gemm16.DOWN_CHUNK)):
        n, k = previous.single11._LAYOUT[kind][0]
        yield (
            f"stage_{kind}_2033", stage,
            dict(W="*bf16", P="*u32", S="*u16", U="*bf16", UP="*u32", US="*u16",
                 Bad="*i32", T="*bf16", start="i32"),
            dict(N=n, K=k, C=chunk, R=16), dict(num_warps=4),
        )
    a, b, warps, stages = gemm16.GATE
    yield (
        "mma_gate_2033", gate,
        dict(X="*bf16", T="*bf16", Y="*bf16", start="i32"),
        dict(C=gemm16.GATE_CHUNK, A=a, B=b),
        dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False),
    )
    a, b, warps, stages = gemm16.DOWN
    yield (
        "mma_down_2033", down,
        dict(X="*bf16", T="*bf16", R="*bf16", Y="*bf16", start="i32"),
        dict(A=a, B=b), dict(num_warps=warps, num_stages=stages),
    )


def sources():
    modules = (
        previous.shared, previous, previous.attention13, previous.attention14,
        previous.attention15, previous.decode14, previous.gemm14, previous.packed_mlp,
        previous.qwen_down9, previous.single11, gemm16,
    )
    paths = {mod.__name__: Path(mod.__file__) for mod in modules}
    paths["results.reuse16.hipcheck"] = Path(__file__)
    return {name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name, path in paths.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    digests = sources()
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
        mode="offline_hip_compile", component="reuse16", kernel_executed=False,
        hardware_timings=False, sources_sha256=digests, triton_version=triton.__version__,
        dtype="bf16", passed=passed, total=len(trials), trials=trials,
    ))
    print(f"HIP offline compilation passed {passed}/{len(trials)} stage checks.")
    return int(not trials or passed != len(trials))


if __name__ == "__main__":
    raise SystemExit(main())
