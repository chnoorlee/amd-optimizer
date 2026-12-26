"""Recompute microbenchmarks and check the saved HIP and pre-launch records.

Only the standard library is needed. Weights, GPU binaries and physical card
identifiers are not distributed, so only their recorded digests are available.
"""
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
from statistics import median

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1] / "amd_optimizer"
LENGTHS = (52, 64, 2033)
METHODS = ("dense", "single", "direct")
SEED = 1203312


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check(ok, label):
    if not ok:
        raise ValueError(label)


def fields(row, **expected):
    for key, value in expected.items():
        check(row[key] == value and type(row[key]) is type(value), f"unexpected {key}")


def source(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def digest(value):
    return re.fullmatch("[a-f0-9]{64}", value) is not None


def launches():
    report = read("load.json")
    fields(report, fields=["utilization_pct", "free_MiB", "power_W"], interval_seconds=1,
           limits=dict(max_utilization_pct=5, min_free_MiB=45500, max_power_W=115))
    jobs = {row["job"]: row for row in report["launches"]}
    check(len(report["launches"]) == 5 and set(jobs) == {"main", "replica", "single", "micro", "pressure"},
          "incomplete launch records")
    reference = read("single/main_inc1.json")
    for job, row in jobs.items():
        run = read(f"native/{job}_direct_memory.json") if job in ("main", "replica") else reference
        fields(row, launched=True, card=int(run["card"]), visible=run["visible"])
        check(digest(row["visible"]) and row["visible"] != hashlib.sha256(b"").hexdigest()
              and len(row["samples"]) == 4, f"{job} GPU identity or sample count")
        for util, free, watts in row["samples"]:
            check(all(type(x) in (int, float) for x in (util, free, watts))
                  and 0 <= util <= 5 and 45500 <= free <= run["device"]["memory_bytes"] / 2**20
                  and 0 < watts <= 115, f"{job} load at launch")
    for key in ("card", "visible"):
        check(len({r[key] for r in jobs.values()}) == 3, f"expected three distinct GPUs by {key}")
    print("Verified four pre-launch samples for each of five jobs.")
    return reference


def micro(reference, *, pressure=False):
    report = read("micro.json")
    names = ("gemm12", "long_down11", "long_gate11", "qwen_prefill9", "single11")
    hashes = {f"{n}.py": source(PACKAGE / f"{n}.py") for n in names}
    hashes["micro.py"] = source(ROOT / "micro.py")
    dev = reference["device"]
    fields(report, mode="layer0_bf16_randn_cuda_events", graph=False, repeats=8, seed=SEED,
           card=reference["card"], torch=dev["torch"], device=dev["name"],
           triton="3.4.0", sources=hashes)
    weights = report["weights_sha256"]
    check(set(weights) == {f"model.layers.0.mlp.{k}_proj.weight" for k in ("gate", "up", "down")}
          and len(set(weights.values())) == 3 and all(map(digest, weights.values())), "weight IDs")
    if pressure:
        report = read("pressure.json")
        fields(report, mode="lower_pressure", torch=dev["torch"], device=dev["name"],
               triton="3.4.0", seed=SEED, repeats=8, weights_sha256=weights)
    print(report["mode"])
    for (op, m), row in zip(itertools.product(("gate", "down"), LENGTHS), report["cases"], strict=True):
        data = reference["storage"][op][0]
        fields(row, op=op, length=m, bit_mismatches=dict.fromkeys(METHODS, 0),
               packed_bytes=data["bytes"], side_rows=data["side_rows"])
        meta = row["direct_gemm"]
        check(all(type(meta[k]) is int for k in ("n_regs", "n_spills", "shared_bytes"))
              and 0 < meta["n_regs"] <= 255 and meta["n_spills"] >= 0
              and 0 < meta["shared_bytes"] <= 101376 and meta["mma_k_widths"] == [2],
              f"{op} {m} compiler resources")
        if pressure:
            fields(row, tile=[128, 16, 4, 1] if m == 2033 else [64, 16 if op == "gate" else 32, 4, 2])
            fields(meta, n_spills=0)
        orders = list(itertools.permutations(METHODS)) * 4
        random.Random(SEED + m).shuffle(orders)
        times = []
        for order, sample in zip(orders, row["samples"], strict=True):
            fields(sample, order=list(order))
            us = sample["us"]
            check(set(us) == set(METHODS) and all(type(v) in (int, float) and math.isfinite(v)
                  and v > 0 for v in us.values()), f"{op} {m} event timings")
            times.append(us)
        medians = {k: median(s[k] for s in times) for k in METHODS}
        gains = {k: median(100 * (1 - s["direct"] / s[k]) for s in times) for k in METHODS[:2]}
        fields(row, median_us=medians, paired_reduction_pct=gains)
        print(f"{op:4} {m:4} median us " + ", ".join(f"{k} {v:.2f}" for k, v in medians.items())
              + f", direct vs single {gains['single']:+.2f}%, spills {meta['n_spills']}")


def hip():
    report = read("hip12.json")
    hashes = {f"amd_optimizer.{n}": source(PACKAGE / f"{n}.py")
              for n in ("gemm12", "embed12", "packed_mlp")}
    fields(report, mode="offline_hip_compile", component="direct12", sources_sha256=hashes,
           triton_version="3.4.0", dtype="bf16", kernel_executed=False, hardware_timings=False,
           total=32, passed=32)
    targets = {"gfx942": 64, "gfx950": 64, "gfx1100": 32, "gfx1201": 32}
    ops = {"embedding_pack": (dict(N=152064, K=3584, S=64), {}),
           "embedding_lookup": (dict(N=152064), dict(num_warps=1, num_stages=1))}
    for m in LENGTHS:
        scale = 2 if m == 2033 else 1
        options = dict(num_warps=2 * scale, num_stages=1)
        ops[f"direct_gate_{m}"] = (dict(M=m, A=64 * scale, B=16 * scale),
                                   dict(options, enable_fp_fusion=False))
        ops[f"direct_down_{m}"] = (dict(M=m, A=64 * scale, B=32 * scale), options)
    pending = set(itertools.product(targets, ops))
    for row in report["trials"]:
        pair = row["arch"], row["op"]
        check(pair in pending, f"unexpected or repeated HIP trial {pair}")
        pending.remove(pair)
        constants, options = ops[row["op"]]
        fields(row, wave_size=targets[row["arch"]], constants=constants, options=options, success=True)
        check(digest(row["hsaco_sha256"]) and row["hsaco_bytes"] > 0
              and row["shared_bytes"] >= 0, f"invalid code object metadata {pair}")
    check(not pending, f"missing HIP trials {pending}")
    print("Verified 32 offline HIP compilation records. No AMD kernels were executed.")


if __name__ == "__main__":
    ref = launches()
    micro(ref)
    micro(ref, pressure=True)
    hip()
