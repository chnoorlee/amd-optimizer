"""Reconcile offline compiler records, tile choices and IR. Does not require a GPU."""
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from onchip17.verify import HIP, MODULES, digest


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check(ok, name):
    if not ok:
        raise ValueError(f"invalid v18 record: {name}")


def header(data, mode, extra=()):
    if mode == "offline_sm89_ttgir":
        hashes = {"ir.py": digest(ROOT / "ir.py")}
    else:
        names = [*MODULES, "amd_optimizer.gemm18", "amd_optimizer.attention18", "results.onchip18.compile", *extra]
        hashes = {name: digest(ROOT.parents[1] / (name.replace(".", "/") + ".py")) for name in names}
        check(data["triton_version"] == "3.4.0", "compiler version")
    check(data["mode"] == mode and data["kernel_executed"] is False and data["hardware_timings"] is False,
          "offline only")
    check(data["sources_sha256"] == hashes, "source hashes")


def configs():
    for m in (52, 64, 2033):
        long = m == 2033
        options = dict(num_warps=8 if long else 4, num_stages=1 if long else 2)
        a = 128 if long else 64
        yield f"mma_down_{m}", (dict(M=m, A=a, B=32 if long else 16), options)
        options = dict(options, enable_fp_fusion=False)
        yield f"mma_gate_{m}", (dict(M=m, A=a, B=16), options)
        if not long:
            for group in ("clean", "mixed"):
                yield f"attention_qkv_{m}_{group}", (dict(M=m, N=4608, A=a, B=16, HAS=group == "mixed"), options)


def signature(op):
    args = dict(X="*bf16", W="*bf16", P="*u32", Bad="*i32")
    if op.startswith("attention"):
        args.update(Signs="*u16", **dict.fromkeys(("BQ", "BK", "BV", "YQ", "YK", "YV"), "*bf16"))
    elif op.startswith("mma_gate"):
        args.update(S="*u16", U="*bf16", UP="*u32", US="*u16", Y="*bf16")
    else:
        args.update(S="*u16", R="*bf16", Y="*bf16")
    return args


def compile_check(report, backend):
    header(report, f"offline_{backend}_compile")
    cuda = backend == "cuda"
    if cuda:
        check((report["arch"], report["ptxas"], report["alignment"]) == ("sm_89", "12.8", 16), "SM89")
    jobs = {(a, k): v for a in (["sm_89"] if cuda else HIP) for k, v in configs()}
    check(report["total"] == len(report["trials"]) == len(jobs), "coverage")
    for row in report["trials"]:
        key = (report["arch"] if cuda else row["arch"], row["op"])
        check(jobs.pop(key, None) == (row["constants"], row["options"]), key)
        check(row["shared_bytes"] > 0, key)
        if cuda:
            check(0 < row["registers"] <= 255 and row["ptx_counts"]["mma.sync."] > 0, key)
            check(row["spill_stores_bytes"] == row["spill_loads_bytes"] == 0, key)
            binary = row["ptx_sha256"]
        else:
            check(row["signature"] == signature(row["op"]) and row["wave_size"] == HIP[key[0]], key)
            check(row["success"] is True and row["hsaco_bytes"] > 0, key)
            binary = row["hsaco_sha256"]
        check(re.fullmatch("[0-9a-f]{64}", binary), key)


def ir_check(ir, picks):
    header(ir, "offline_sm89_ttgir")
    shapes = {"mma_gate_2033": ["128x16"] * 2, "mma_down_2033": ["128x32"] * 2,
              "mma_down_52": ["64x16"], "mma_down_64": ["64x16"]}
    check(ir["dot_columns"] == ["lhs", "rhs", "accumulator"] and ir["ops"].keys() == shapes.keys(), "IR coverage")
    for op, item in ir["ops"].items():
        check(item["ptx_sha256"] == picks[op]["ptx_sha256"] and item["stores"] == shapes[op], op)
        dots = item["dots"]
        if op.endswith("_2033"):
            check(len(dots) == 16, op)
            for (x, w, acc), (y, v, other) in zip(dots[::2], dots[1::2], strict=True):
                check(x != y and w == v and acc != other, "shared RHS")
        else:
            check(len(dots) == 32, op)


def sweep_check(sweep, picks):
    header(sweep, "offline_sm89_sweep", ["results.onchip18.sweep"])
    check((sweep["arch"], sweep["ptxas"], sweep["alignment"]) == ("sm_89", "12.8", 16), "sweep target")
    long = [(64, 4, 2), (128, 8, 1), (128, 8, 2), (256, 16, 1)]
    short = [(64, 4, 1), (64, 2, 1), (64, 8, 1), (64, 4, 2), (64, 8, 2)]
    expected = {(op, a, w, s) for op in ("mma_down_52", "mma_down_64", "mma_gate_2033", "mma_down_2033")
                for a, w, s in (long if op.endswith("_2033") else short)}
    selected = set()
    for item in sweep["trials"]:
        op, c, o = item["op"], item["constants"], item["options"]
        key = op, c["A"], o["num_warps"], o["num_stages"]
        check(key in expected, key)
        expected.remove(key)
        pick = picks[op]
        check(c == dict(pick["constants"], A=c["A"]) and
              o == dict(pick["options"], num_warps=key[2], num_stages=key[3]), key)
        if c == pick["constants"] and o == pick["options"]:
            check(pick == item, op)
            selected.add(op)
    check(not expected and len(selected) == 4, "missing sweep rows")


if __name__ == "__main__":
    cuda = read("cuda18.json")
    compile_check(cuda, "cuda")
    compile_check(read("hip18.json"), "hip")
    picks = {r["op"]: r for r in cuda["trials"]}
    ir_check(read("ir18.json"), picks)
    sweep_check(read("sweep18.json"), picks)
    print("Checked v18 compiler records: 10 SM89, 40 HIP, 4 IR extracts, 18 sweep rows. No GPU execution.")
