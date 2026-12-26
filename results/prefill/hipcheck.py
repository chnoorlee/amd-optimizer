"""Offline HIP compilation only. Produces code objects without executing a GPU kernel."""

import argparse
import hashlib
import os
from pathlib import Path
import sys

for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[name] = ""

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from amd_optimizer import qwen_down9 as down, qwen_head9 as head, qwen_prefill9 as gate
from amd_optimizer.offline import TARGETS
from amd_optimizer.storage import write_json


def jobs():
    """Match the production options, including the two distinct short prompt shapes."""
    long, split, merge = down.kernels()
    for m in sorted(gate.SUPPORTED):
        a, b, c, d, group, warps, stages = gate.config(m)
        yield (
            f"gate_up_{m}", gate.kernel(), dict.fromkeys(("X", "Gate", "Up", "Y"), "*bf16"),
            dict(M=m, A=a, B=b, C=c, D=d, GROUP=group),
            dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False),
        )
        if m == 2033:
            yield (
                f"down_{m}", long, dict.fromkeys(("X", "W", "R", "Y"), "*bf16"),
                dict(M=m, A=128, B=64, G=8), dict(num_warps=4, num_stages=3),
            )
        else:
            yield (
                f"down_split_{m}", split, dict.fromkeys(("X", "W", "P"), "*bf16"),
                dict(M=m, A=64, B=32), dict(num_warps=2, num_stages=5),
            )
            yield (
                f"down_merge_{m}", merge, dict.fromkeys(("P", "R", "Y"), "*bf16"),
                dict(M=m, B=256), dict(num_warps=2),
            )

    pack, decode = head._kernels()
    _, b, warps, u, _ = head.TILE
    yield (
        "lm_pack", pack, dict(W="*bf16", Packed="*u32", Signs="*u8", Invalid="*i32"),
        dict(N=head.VOCAB), {},
    )
    yield (
        "lm_head", decode,
        dict(X="*bf16", W="*bf16", Packed="*u32", Signs="*u8", Bad="*i32",
             Seen="*i1", Y="*bf16", Partial="*i32"),
        dict(N=head.VOCAB, B=b, U=u//8, EOS0=151645, EOS1=151643),
        dict(num_warps=warps, num_stages=1, enable_fp_fusion=False),
    )


def packed_jobs():
    """Only the selected Gate-Up and Down variants are used by PackedPlan."""
    from amd_optimizer.packed_bench import TILES
    from amd_optimizer.packed_mlp import _kernels

    pack, pair, project = _kernels()
    for name, n, k in (("gate", 18944, 3584), ("down", 3584, 18944)):
        yield (
            f"pack_{name}", pack,
            dict(W="*bf16", Packed="*u32", Signs="*u8", Invalid="*i32"),
            dict(N=n, K=k, S=32), {},
        )
    b, w, u = TILES["gate"]
    yield (
        "decode_gate", pair,
        dict(X="*bf16", G="*bf16", P="*u32", Signs="*u8", Up="*bf16",
             UP="*u32", USigns="*u8", Bad="*i32", Y="*bf16"),
        dict(BM=b, U=u//8), dict(num_warps=w, num_stages=1, enable_fp_fusion=False),
    )
    b, w, u = TILES["down"]
    yield (
        "decode_down", project,
        dict(X="*bf16", W="*bf16", P="*u32", Signs="*u8", Bad="*i32", R="*bf16", Y="*bf16"),
        dict(K=18944, S=32, BM=b, U=u//8), dict(num_warps=w, num_stages=1),
    )


def compile_job(target, kernel, signature, constants, options):
    signature = dict(signature, **dict.fromkeys(constants, "constexpr"))
    if list(signature) != kernel.arg_names:
        raise ValueError("kernel argument mismatch")
    source = ASTSource(kernel, signature=signature, constexprs=constants)
    compiled = triton.compile(source, target=target, options=options)
    binary = compiled.asm["hsaco"]
    if compiled.metadata.arch != target.arch or not binary.startswith(b"\x7fELF"):
        raise ValueError("unexpected HIP architecture or object signature")
    return dict(success=True, hsaco_bytes=len(binary), shared_bytes=compiled.metadata.shared,
                hsaco_sha256=hashlib.sha256(binary).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--packed", action="store_true")
    args = parser.parse_args()
    output = args.output
    modules, component, stages = (gate, down, head), "qwen_prefill9", jobs
    if args.packed:
        from amd_optimizer import packed_mlp, packed_bench

        modules, component, stages = (packed_mlp, packed_bench), "packed_mlp", packed_jobs
    if output.exists():
        parser.error("choose a new output file")
    digests = {
        mod.__name__: hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
        for mod in modules
    }
    trials = []
    for arch, wave in TARGETS.items():
        target = GPUTarget("hip", arch, wave)
        for name, kernel, signature, constants, options in stages():
            print(arch, name, flush=True)
            row = dict(arch=arch, wave_size=wave, op=name, constants=constants, options=options)
            try:
                row.update(compile_job(target, kernel, signature, constants, options))
            except Exception as exc:
                # Compiler diagnostics can include machine-local paths.
                print(exc, file=sys.stderr)
                row.update(success=False, error_type=type(exc).__name__)
            trials.append(row)
    passed = sum(t["success"] for t in trials)
    report = dict(
        mode="offline_hip_compile", component=component, kernel_executed=False,
        hardware_timings=False, sources_sha256=digests, triton_version=triton.__version__,
        dtype="bf16", passed=passed, total=len(trials), trials=trials,
    )
    write_json(output, report)
    print(f"HIP offline compilation passed {passed}/{len(trials)} stage checks.")
    return int(not trials or passed != len(trials))


if __name__ == "__main__":
    raise SystemExit(main())
