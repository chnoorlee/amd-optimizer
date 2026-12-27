"""Inspect aligned SM89 MLP specializations offline, without launching a GPU."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from results.reuse16 import hipcheck as spec  # Hides devices before importing Triton.
from triton.backends.nvidia.compiler import get_ptxas
from triton.compiler import ASTSource


def assemble(ptx, tool, fusion):
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "kernel.ptx"
        src.write_text(ptx, encoding="utf-8")
        flags = [] if fusion else ["--fmad=false"]
        result = subprocess.run([tool.path, "-lineinfo", *flags, "-v", "--gpu-name=sm_89",
                                 str(src), "-o", str(src.with_suffix(".o"))],
                                capture_output=True, text=True, check=True)
    fields = {}
    for key, pattern in (("registers", r"Used (\d+) registers"),
                         ("spill_stores_bytes", r"(\d+) bytes spill stores"),
                         ("spill_loads_bytes", r"(\d+) bytes spill loads"),
                         ("stack_bytes", r"(\d+) bytes stack frame")):
        values = re.findall(pattern, result.stderr)
        if len(values) != 1:
            raise ValueError(f"ambiguous ptxas field {key}")
        fields[key] = int(values[0])
    return fields


def inspect(job, tool):
    name, kernel, signature, constants, options = job
    # Device pointers are aligned and every strip starts at a multiple of 16 rows.
    if not all(t.startswith("*") or k == "start" for k, t in signature.items()):
        raise ValueError("unexpected argument type")
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(signature))}
    types = {**signature, **dict.fromkeys(constants, "constexpr")}
    if list(types) != kernel.arg_names:
        raise ValueError("unexpected signature order")
    source = ASTSource(kernel, signature=types, constexprs=constants, attrs=attrs)
    binary = spec.triton.compile(source, target=spec.GPUTarget("cuda", 89, 32), options=options)
    ptx = binary.asm["ptx"]
    counts = {op: ptx.count(op) for op in ("mma.sync.", "ldmatrix.sync.", "cp.async.ca.",
                                         "cp.async.cg.", "cp.async.wait_group")}
    return dict(op=name, constants=constants, options=options, shared_bytes=binary.metadata.shared,
                ptx_counts=counts, ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest(),
                **assemble(ptx, tool, options.get("enable_fp_fusion", True)))


def jobs(revision, module):
    for job in module.jobs():
        name, kernel, signature, constants, options = job
        if not name.startswith(("mma_gate_", "mma_down_", "stage_")):
            continue
        yield job
        if revision == 16 and name == "mma_down_2033":
            # Isolate spills by halving the output width or reducing pipeline depth.
            yield ("down_n64_candidate", kernel, signature, dict(constants, B=64), options)
            yield ("down_depth2_candidate", kernel, signature, constants, dict(options, num_stages=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new file")
    tool = get_ptxas()
    rows = []
    for revision, module in ((15, spec.previous), (16, spec)):
        for job in jobs(revision, module):
            row = inspect(job, tool)
            rows.append(dict(revision=revision, **row))
            print(revision, row["op"], row["registers"], row["shared_bytes"],
                  row["spill_stores_bytes"], row["spill_loads_bytes"], row["ptx_counts"], flush=True)
    digests = spec.sources()
    digests["results.reuse16.cuda_resources"] = hashlib.sha256(
        Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    spec.write_json(args.output, dict(mode="offline_cuda_compile", arch="sm_89", alignment=16,
                    kernel_executed=False, hardware_timings=False, sources_sha256=digests,
                    triton=spec.triton.__version__, ptxas=tool.version, trials=rows))


if __name__ == "__main__":
    main()
