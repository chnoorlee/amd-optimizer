"""Repeat a focused SM89 comparison of tiles, stages and warp counts. No device required."""
import argparse
import hashlib
from pathlib import Path

from results.onchip18.compile import base, cuda_resources, digests, jobs


def candidates(name):
    if name.endswith("_2033"):
        gate = "gate" in name
        for a, w, s in ((64, 4, 2), (128, 8, 1), (128, 8, 2), (256, 16, 1)):
            yield a, 16 if gate else 32, w, s
    elif name.startswith("mma_down_"):
        for w, s in ((4, 1), (2, 1), (8, 1), (4, 2), (8, 2)):
            yield 64, 16, w, s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output path")
    tool = cuda_resources.get_ptxas()
    rows = []
    sources = digests()
    sources["results.onchip18.sweep"] = hashlib.sha256(
        Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    for name, kernel, signature, constants, options in jobs():
        for a, b, w, s in candidates(name):
            row = cuda_resources.inspect((name, kernel, signature, dict(constants, A=a, B=b),
                                          dict(options, num_warps=w, num_stages=s)), tool)
            rows.append(row)
            print(name, a, b, w, s, row["spill_stores_bytes"], row["spill_loads_bytes"])
    base.write_json(args.output, dict(mode="offline_sm89_sweep", kernel_executed=False,
                    hardware_timings=False, sources_sha256=sources, arch="sm_89", alignment=16,
                    ptxas=tool.version, triton_version=base.triton.__version__, trials=rows))


if __name__ == "__main__":
    main()
