"""Check long operand reuse and short Down store shapes in v18 SM89 IR."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from triton.compiler import ASTSource
from results.onchip18.compile import base, jobs


def extract(ir, m):
    dots, stores = [], []
    shape = (128, 32) if m == 2033 else (64, 16)
    for line in ir.splitlines():
        if " = tt.dot " in line:
            match = re.search(r" = tt\.dot %(\w+(?:#\d+)?), %(\w+(?:#\d+)?), %(\w+(?:#\d+)?),", line)
            lhs, rhs = shape
            if not match or f"{lhs}x32xbf16" not in line or f"32x{rhs}xbf16" not in line:
                raise ValueError("unexpected dot operands")
            dots.append(match.groups())
        if line.strip().startswith("tt.store "):
            stores.append(re.search(r"tensor<(\d+x\d+)x!tt.ptr<bf16>", line).group(1))
    return dict(dots=dots, stores=stores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cuda_report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output path")
    archive = json.loads(args.cuda_report.read_text(encoding="utf-8"))
    digests = {row["op"]: row["ptx_sha256"] for row in archive["trials"]}
    evidence = {}
    for name, kernel, signature, constants, opts in jobs():
        if constants["M"] != 2033 and not name.startswith("mma_down_"):
            continue
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(signature))}
        types = {**signature, **dict.fromkeys(constants, "constexpr")}
        source = ASTSource(kernel, signature=types, constexprs=constants, attrs=attrs)
        binary = base.triton.compile(source, target=base.GPUTarget("cuda", 89, 32), options=opts)
        ptx = hashlib.sha256(binary.asm["ptx"].encode()).hexdigest()
        if ptx != digests[name]:
            raise ValueError(f"PTX mismatch for {name}")
        evidence[name] = dict(ptx_sha256=ptx, **extract(binary.asm["ttgir"], constants["M"]))
    source_id = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    base.write_json(args.output, dict(mode="offline_sm89_ttgir", kernel_executed=False,
                    hardware_timings=False, sources_sha256={"ir.py": source_id},
                    dot_columns=["lhs", "rhs", "accumulator"], ops=evidence))


if __name__ == "__main__":
    main()
