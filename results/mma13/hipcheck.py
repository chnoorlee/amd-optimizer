"""Compile v13 MLP and attention kernels for HIP without running a GPU."""
import argparse
import hashlib
from pathlib import Path
import sys

# Disable GPU visibility before importing Triton or PyTorch.
from results.prefill.hipcheck import GPUTarget, TARGETS, compile_job, triton

from amd_optimizer import attention13, gemm13, layout13, packed_mlp, qwen_down9, single11
from amd_optimizer.storage import write_json


def jobs():
    gate, down = gemm13.kernels()
    # GEMM views pairs of tail bytes as uint16. The GEMV and packing kernels use uint8.
    for m in sorted(gemm13.SUPPORTED):
        a, b, warps, stages = gemm13.GATE[m == 2033]
        yield (
            f"mma_gate_{m}", gate,
            dict(X="*bf16", W="*bf16", P="*u16", S="*u16", U="*bf16",
                 UP="*u16", US="*u16", Bad="*i32", Y="*bf16"),
            dict(M=m, A=a, B=b),
            dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False),
        )
        a, b, warps, stages = gemm13.DOWN[m == 2033]
        yield (
            f"mma_down_{m}", down,
            dict(X="*bf16", W="*bf16", P="*u16", S="*u16", Bad="*i32", R="*bf16", Y="*bf16"),
            dict(M=m, A=a, B=b), dict(num_warps=warps, num_stages=stages),
        )
        if m != 2033:
            yield (
                f"down_merge_{m}", qwen_down9.kernels()[2],
                dict(P="*bf16", R="*bf16", Y="*bf16"),
                dict(M=m, B=256), dict(num_warps=2),
            )

    pair, project, pack, restore = layout13.kernels()
    for kind in ("gate", "down"):
        (n, k), _, lanes, rows, warps, unroll = single11._LAYOUT[kind]
        yield (
            f"stripe_pack_{kind}", pack,
            dict(W="*bf16", P="*u16", S="*u8", Bad="*i32"),
            dict(N=n, K=k), dict(num_warps=4),
        )
        yield (
            f"stripe_restore_{kind}", restore,
            dict(W="*bf16", P="*u16", S="*u8", Bad="*i32", Out="*u16"),
            dict(N=n, K=k, T=256), dict(num_warps=4),
        )
        options = dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)
        if kind == "gate":
            yield (
                "stripe_gate", pair,
                dict(X="*bf16", G="*bf16", P="*u16", Tail="*u8", Up="*bf16",
                     UP="*u16", UTail="*u8", Bad="*i32", Y="*bf16"),
                dict(BM=rows, U=unroll), options,
            )
        else:
            yield (
                "stripe_down", project,
                dict(X="*bf16", W="*bf16", P="*u16", Tail="*u8", Bad="*i32", R="*bf16", Y="*bf16"),
                dict(K=k, S=lanes, BM=rows, U=unroll), options,
            )

    # Attention keeps the v11 planes. QKV has three bias pointers and O
    # reuses those argument positions for its residual.
    k = attention13.SIZES[0]
    for kind, n in (("qkv", sum(attention13.SIZES)), ("o", k)):
        yield (
            f"attention_pack_{kind}", packed_mlp._kernels()[0],
            dict(W="*bf16", Packed="*u32", Signs="*u8", Invalid="*i32"),
            dict(N=n, K=k, S=16), {},
        )
        yield (
            f"attention_restore_{kind}", single11.kernels()[3],
            dict(W="*bf16", P="*u32", Signs="*u8", Bad="*i32", Out="*u16"),
            dict(N=n, K=k, S=16, T=256), dict(num_warps=4),
        )
        yield (
            f"attention_mv_{kind}", attention13.kernel(),
            dict(X="*bf16", W="*bf16", P="*u32", Signs="*u8", Bad="*i32",
                 B1="*bf16", B2="*bf16", B3="*bf16", Y="*bf16"),
            dict(N=n, T=attention13.BM), dict(attention13.OPTIONS),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    digests = {
        mod.__name__: hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
        for mod in (attention13, gemm13, layout13, packed_mlp, qwen_down9, single11)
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
        mode="offline_hip_compile", component="mma13", kernel_executed=False,
        hardware_timings=False, sources_sha256=digests, triton_version=triton.__version__,
        dtype="bf16", passed=passed, total=len(trials), trials=trials,
    ))
    print(f"HIP offline compilation passed {passed}/{len(trials)} stage checks.")
    return int(not trials or passed != len(trials))


if __name__ == "__main__":
    raise SystemExit(main())
