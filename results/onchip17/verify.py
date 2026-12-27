"""Check the archived v17 offline reports. Does not execute kernels or load weights."""

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
HIP = {"gfx942": 64, "gfx950": 64, "gfx1100": 32, "gfx1201": 32}
MODULES = (
    "amd_optimizer.attention13 amd_optimizer.attention14 amd_optimizer.attention15 "
    "amd_optimizer.decode14 amd_optimizer.gemm14 amd_optimizer.packed_mlp "
    "amd_optimizer.qwen_down9 amd_optimizer.single11 amd_optimizer.gemm16 "
    "amd_optimizer.gemm17 amd_optimizer.attention17 results.register14.hipcheck "
    "results.register15.hipcheck results.reuse16.hipcheck results.reuse16.cuda_resources "
    "results.onchip17.compile"
).split()


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def require(condition, label):
    if not condition:
        raise ValueError(f"invalid v17 evidence: {label}")


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def header(report, mode, sources):
    require(report["mode"] == mode and report["kernel_executed"] is False
            and report["hardware_timings"] is False, mode)
    require(report["sources_sha256"] == sources, f"{mode} source hashes")


def configs():
    jobs = {}
    for m in (52, 64, 2033):
        options = dict(num_warps=4, num_stages=2, enable_fp_fusion=False)
        jobs[f"mma_gate_{m}"] = dict(M=m, A=64, B=16), options
        jobs[f"mma_down_{m}"] = dict(M=m, A=64, B=32), dict(num_warps=4, num_stages=2 if m == 2033 else 1)
        if m != 2033:
            for kind in ("clean", "mixed"):
                jobs[f"attention_o_{m}_{kind}"] = dict(M=m, A=64, B=16, HAS=kind == "mixed"), options
    return jobs


def compilation(report, backend):
    root = ROOT.parents[1]
    sources = {name: digest(root / (name.replace(".", "/") + ".py")) for name in MODULES}
    header(report, f"offline_{backend}_compile", sources)
    cuda = backend == "cuda"
    if cuda:
        require(report["arch"] == "sm_89" and report["alignment"] == 16, "CUDA target")
    expected = {(arch, op): cfg for arch in (["sm_89"] if cuda else HIP) for op, cfg in configs().items()}
    require(report["total"] == len(report["trials"]) == len(expected), f"{backend} coverage")
    for item in report["trials"]:
        arch = report["arch"] if cuda else item["arch"]
        key = arch, item["op"]
        require(expected.pop(key, None) == (item["constants"], item["options"]), key)
        require(item["shared_bytes"] >= 0, key)
        if cuda:
            require(0 < item["registers"] <= 255 and item["ptx_counts"]["mma.sync."] > 0, key)
            require(item["spill_stores_bytes"] == item["spill_loads_bytes"] == 0, key)
            binary = item["ptx_sha256"]
        else:
            signature = dict(X="*bf16", W="*bf16", P="*u32", Bad="*i32", Y="*bf16")
            if item["op"].startswith("mma_gate_"):
                signature.update(S="*u16", U="*bf16", UP="*u32", US="*u16")
            elif item["op"].startswith("mma_down_"):
                signature.update(S="*u16", R="*bf16")
            else:
                signature.update(Signs="*u16", R="*bf16")
            require(item["signature"] == signature, key)
            require(item["success"] is True and item["wave_size"] == HIP[arch] and item["hsaco_bytes"] > 0, key)
            binary = item["hsaco_sha256"]
        require(re.fullmatch("[0-9a-f]{64}", binary), key)


def reuse(report):
    header(report, "offline_sm89_ttgir", {"ir.py": digest(ROOT / "ir.py")})
    hashes = {x["op"]: x["ptx_sha256"] for x in read("cuda17.json")["trials"]}
    require(report["dot_columns"] == ["lhs", "rhs", "accumulator"], "dot schema")
    shapes = {"mma_gate_2033": "64x16", "mma_down_2033": "64x32"}
    require(report["ops"].keys() == shapes.keys(), "long specializations")
    for op, shape in shapes.items():
        item = report["ops"][op]
        require(item["ptx_sha256"] == hashes[op] and item["stores"] == [shape] * 2, op)
        dots = item["dots"]
        # In Triton 3.4 each of the two branches has four pairs of dots.
        # Compare adjacent instructions only. SSA names can repeat across regions.
        require(len(dots) == 16, op)
        for (x, w, acc), (y, v, other) in zip(dots[::2], dots[1::2], strict=True):
            require(x != y and w == v and acc != other, f"{op} paired RHS")


def weights(report):
    header(report, "cpu_reference_pack_and_field_check", {
        "gemm17.py": digest(ROOT.parents[1] / "amd_optimizer/gemm17.py"),
        "weights.py": digest(ROOT / "weights.py"),
    })
    hashes = report["weights_sha256"]
    expected = {f"model.layers.{i}.mlp.{slot}_proj.weight"
                for i in range(28) for slot in ("gate", "up", "down")}
    require(set(hashes) == expected and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()),
            "84 weight hashes")
    first = read("../direct12/micro.json")["weights_sha256"]
    require({k: h for k, h in hashes.items() if k.startswith("model.layers.0.")} == first, "v12 layer 0")
    storage = read("../reuse16/native/main_reuse_memory.json")["storage"]
    side = [{"gate": g["side_rows"], "down": d["side_rows"]}
            for g, d in zip(storage["gate"], storage["down"], strict=True)]
    require(len(side) == 28 and report["side_rows"] == side, "v16 exception rows")
    total = 84 * 3584 * 18944
    exceptions = sum(2 * 3584 * row["gate"] + 18944 * row["down"] for row in side)
    require(report["elements"] == total and report["exception_elements"] == exceptions
            and report["packed_elements"] == total - exceptions and report["mismatches"] == 0,
            "BF16 element counts")


if __name__ == "__main__":
    for backend in ("cuda", "hip"):
        compilation(read(f"{backend}17.json"), backend)
    reuse(read("ir17.json"))
    weights(read("weights17.json"))
    print("v17 offline reports checked: 10 SM89, 40 HIP, 84 BF16 weight matrices. No GPU execution.")
