"""Inspect v17's changed prefill paths with GPU visibility disabled."""
import argparse
import hashlib
from pathlib import Path

from results.reuse16 import hipcheck as base
from results.reuse16 import cuda_resources
from amd_optimizer import gemm17, attention17


def jobs():
    gate, down = gemm17.kernels()
    for name, _, signature, constants, opts in base.previous.jobs():
        m = constants.get("M")
        if name.startswith(("mma_gate_", "mma_down_")):
            joint = name.startswith("mma_gate_")
            tile = (gemm17.GATE if joint else gemm17.DOWN)[m == 2033]
            a, b, warps, stages = tile
            yield (name, gate if joint else down, signature, dict(M=m, A=a, B=b),
                   dict(opts, num_warps=warps, num_stages=stages))
        elif name.startswith("attention_mm_o_") and m in attention17.SHORT:
            yield (name.replace("mm_o", "o"), attention17.kernel(),
                   dict(X="*bf16", W="*bf16", P="*u32", Signs="*u16", Bad="*i32", R="*bf16", Y="*bf16"),
                   dict(M=m, A=attention17.TILE[0], B=attention17.TILE[1], HAS=constants["HAS"]),
                   dict(attention17.OPTIONS))


def digests():
    result = base.sources()
    for mod in (gemm17, attention17, cuda_resources):
        result[mod.__name__] = hashlib.sha256(Path(mod.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    result["results.onchip17.compile"] = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["hip", "cuda"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output path")
    configs = list(jobs())
    if len({job[0] for job in configs}) != len(configs) or len(configs) != 10:
        raise ValueError("expected six MLP shapes and four O projection specializations")
    result = dict(mode=f"offline_{args.backend}_compile", kernel_executed=False, hardware_timings=False,
                  triton_version=base.triton.__version__, sources_sha256=digests())
    rows = []
    if args.backend == "cuda":
        tool = cuda_resources.get_ptxas()
        result.update(arch="sm_89", alignment=16, ptxas=tool.version)
        for job in configs:
            row = cuda_resources.inspect(job, tool)
            print(row["op"], row["registers"], row["shared_bytes"], row["spill_stores_bytes"],
                  row["spill_loads_bytes"], row["ptx_counts"], flush=True)
            rows.append(row)
    else:
        for arch, wave in base.TARGETS.items():
            target = base.GPUTarget("hip", arch, wave)
            for name, kernel, signature, constants, options in configs:
                print(arch, name, flush=True)
                info = base.compile_job(target, kernel, signature, constants, options)
                if not info["success"]:
                    raise RuntimeError(f"compilation failed for {arch} {name}")
                rows.append(dict(arch=arch, wave_size=wave, op=name, signature=signature,
                                 constants=constants, options=options, **info))
    result.update(total=len(rows), trials=rows)
    base.write_json(args.output, result)


if __name__ == "__main__":
    main()
