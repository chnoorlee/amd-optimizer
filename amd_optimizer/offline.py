"""Compile HIP code objects without launching a kernel or measuring a GPU."""

import argparse
import sys
from pathlib import Path

from .kernels import Config, _block_width, _kernel, candidates
from .storage import write_json

TARGETS = {"gfx942": 64, "gfx950": 64, "gfx1100": 32, "gfx1201": 32}


def _compile(arch: str, width: int, dtype: str, config: Config) -> int:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("hip", arch, TARGETS[arch])
    constants = {"WIDTH": width, "BLOCK": _block_width(width), "ROWS": config.rows_per_program}
    signature = dict.fromkeys(("X", "RESIDUAL", "WEIGHT", "OUTPUT", "SUMMED"), "*" + dtype)
    signature.update(n_rows="i32", eps="fp32")
    signature.update(dict.fromkeys(constants, "constexpr"))
    source = ASTSource(_kernel(), signature=signature, constexprs=constants)
    compiled = triton.compile(source, target=target, options={"num_warps": config.num_warps})
    binary = compiled.asm["hsaco"]
    if compiled.metadata.arch != arch or not binary.startswith(b"\x7fELF"):
        raise ValueError("HIP code object or target architecture is invalid")
    return len(binary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/hip_compile.json"))
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--arch", choices=tuple(TARGETS))
    args = parser.parse_args()
    try:
        _block_width(args.width)
    except ValueError as exc:
        parser.error(str(exc))

    trials = []
    for arch in ([args.arch] if args.arch else TARGETS):
        wave = TARGETS[arch]
        for config in candidates(args.width, "rocm", wave):
            row = {"arch": arch, "wave_size": wave, "config": config.key()}
            try:
                size = _compile(arch, args.width, args.dtype, config)
            except Exception as exc:
                # Compiler diagnostics can contain local paths. Keep them out of the report.
                print(f"{arch} {config.key()}: {exc}", file=sys.stderr)
                row.update(success=False, hsaco_bytes=None, error_type=type(exc).__name__)
            else:
                row.update(success=True, hsaco_bytes=size)
            trials.append(row)

    passed = sum(row["success"] for row in trials)
    report = {
        "mode": "offline_hip_compile",
        "hardware_timings": False,
        "kernel_executed": False,
        "triton_version": getattr(sys.modules.get("triton"), "__version__", None),
        "width": args.width,
        "dtype": args.dtype,
        "passed": passed,
        "total": len(trials),
        "trials": trials,
    }
    write_json(args.out, report)
    print(f"HIP offline compilation: {passed}/{len(trials)} passed. No GPU execution or timings.")
    return int(not trials or passed != len(trials))


if __name__ == "__main__":
    raise SystemExit(main())
