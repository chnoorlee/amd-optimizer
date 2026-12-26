"""Verify the v14 launch log, layer-zero CUDA samples and offline HIP records.

Run with Python 3.10+ from a checkout. This reads saved evidence only. It does
not load model weights, execute GPU kernels or regenerate code objects.
"""

import itertools
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1] / "amd_optimizer"
sys.path.insert(0, str(ROOT.parent))
from mma13.check_extra import LENGTHS, SEED, TARGETS, check, digest, fields, source, tile as old_tile

METHODS = ("v12", "v13", "v14")
OPS = ("gate", "down", "qkv", "o")
# First recorded in the v14 layer-zero run. These pin the seven raw BF16
# tensor digests so later changes to micro.json are detected offline.
ATTENTION_SHA256 = {
    "q_proj.weight": "d2bbccdb5f2f2ff17e2e5d4798e20e549e7cc7f4035323e414069da50f850fa9",
    "q_proj.bias": "649100b462c49935eb75517ad90cc99bc748614c5a295202fd8569209e6275fc",
    "k_proj.weight": "cebad24a60f2ec43ec037ed65b38ce741fb03d88e1fd38beb60917103bc632ed",
    "k_proj.bias": "43267c3641bc1dd9d5c90a4ceabba9fcd0630dd63c85fc8344b6aa1cc154848e",
    "v_proj.weight": "3cf3a2c91bc7953b4069e6e1f628abd8a3178f8184519cc0c8e008d4adaccb9d",
    "v_proj.bias": "2cc1e6d7dbadd498bcaab48433acfb84e0b6f51c31f73f7c501430c36ec4fa99",
    "o_proj.weight": "1433c2fedec7a47a940f764f9436c68c822c1f67e8819f09ee457ee9c1822b29",
}


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def launches():
    log = read("load.json")
    fields(log, fields=["utilization_pct", "free_MiB", "power_W"], interval_seconds=1,
           limits=dict(max_utilization_pct=15, min_free_MiB=40000, max_power_W=130))
    jobs = {row["job"]: row for row in log["launches"]}
    check(len(log["launches"]) == 6 and set(jobs) == {
        "main", "replica", "direct", "mma", "micro", "sweep"},
          "incomplete launch records")
    reference = read("native/main_register_memory.json")
    dev = reference["device"]
    fields(dev, name="NVIDIA GeForce RTX 4090", arch="89", backend="cuda", runtime="12.8",
           wave_size=32, torch="2.8.0+cu128", triton="3.4.0")
    # A finished job's card may be reused. One card must always map to one
    # visible-device digest, and no digest can refer to two different cards.
    cards, identities = {}, {}
    for job, row in jobs.items():
        if job in ("micro", "sweep"):
            run = read(f"{job}.json")
            fields(run, device=dev["name"], triton=dev["triton"], torch=dev["torch"])
        else:
            if job in ("main", "replica"):
                run = read(f"native/{job}_register_memory.json")
                fields(run, card="3" if job == "main" else "5")
            else:
                run = read(f"{job}/main_inc1.json")
                fields(run, native=job, new_tokens=1, complete=True)
            fields(run, revision=14, custom="register", device=dev, model=reference["model"],
                   storage=reference["storage"], attention_storage=reference["attention_storage"])
        card = row["card"]
        visible = row["visible"]
        check(type(card) is int and card >= 0 and digest(visible), f"{job} identity")
        fields(row, launched=True)
        fields(run, card=str(card), visible=visible)
        check(cards.setdefault(card, visible) == visible and identities.setdefault(visible, card) == card,
              f"{job} inconsistent GPU identity")
        check(len(row["samples"]) == 4, f"{job} sample count")
        for util, free, watts in row["samples"]:
            check(all(type(x) in (int, float) for x in (util, free, watts))
                  and 0 <= util <= 15 and 40000 <= free <= dev["memory_bytes"] / 2**20
                  and 0 < watts <= 130, f"{job} load at launch")
    print(f"Checked four pre-launch samples for each of six jobs on {len(cards)} GPUs.")
    return reference


def tile(kind, m, method):
    if method != "v14":
        return old_tile(kind, m, method)
    if kind == "gate":
        a, b, warps, stages = (256, 16, 4, 1) if m == 2033 else (64, 16, 4, 1)
    elif kind == "down":
        a, b, warps, stages = (128, 64, 4, 1) if m == 2033 else (64, 16, 2, 1)
    else:
        a, b, warps, stages = (128, 64, 4, 1) if m == 2033 else (32, 32, 4, 2)
    return dict(tokens_per_cta=a, projected_cols_per_cta=b, warps=warps, stages=stages,
                m_tiles_per_weight_block=math.ceil(m / a))


def resources(row, methods):
    data = row["resources"]
    check(set(data) == set(methods), "missing or unexpected compiler metadata")
    for method, info in data.items():
        check(all(type(info[k]) is int for k in ("n_regs", "n_spills", "shared", "mma_sync"))
              and 0 < info["n_regs"] <= 255 and info["n_spills"] >= 0
              and 0 <= info["shared"] <= 101376 and info["mma_sync"] > 0,
              f"{row['op']} {row['length']} {method} compiler metadata")


def timings(row, seen):
    op, m = row["op"], row["length"]
    orders = list(itertools.permutations(METHODS)) * 4
    random.Random(SEED + m).shuffle(orders)
    times = {name: [] for name in METHODS}
    for order, sample in zip(orders, row["samples"], strict=True):
        fields(sample, order=list(order))
        us = sample["us"]
        check(set(us) == set(METHODS) and all(type(v) in (int, float) and math.isfinite(v)
              and v > 0 for v in us.values()), f"{op} {m} event timings")
        for name, value in us.items():
            times[name].append(value)
    for name, values in times.items():
        series = tuple(sorted(values))
        check(series not in seen, f"copied {op} {m} {name} timings")
        seen.add(series)
    medians = {k: median(v) for k, v in times.items()}
    gains = {k: median(100 * (1 - a / b) for a, b in zip(times["v14"], times[k], strict=True))
             for k in ("v12", "v13")}
    fields(row, median_us=medians, v14_paired_reduction_pct=gains)
    print(f"{op:4} {m:4} median us " + ", ".join(f"{k} {v:.2f}" for k, v in medians.items())
          + ", v14 paired reduction " + ", ".join(f"vs {k} {v:+.2f}%" for k, v in gains.items()))


def micro(reference):
    report = read("micro.json")
    paths = [ROOT / "micro.py", ROOT.parent / "direct12" / "micro.py"]
    paths.extend(PACKAGE / f"{name}.py" for name in
                 ("gemm12", "gemm13", "gemm14", "layout13", "single11", "qwen_down9",
                  "attention13", "attention14", "decode14"))
    hashes = {f"{p.parent.name}/{p.name}": source(p) for p in paths}
    dev = reference["device"]
    prior = read("../direct12/micro.json")
    weights = prior["weights_sha256"].copy()
    check(set(weights) == {f"model.layers.0.mlp.{k}_proj.weight" for k in ("gate", "up", "down")}
          and len(set(weights.values())) == 3 and all(map(digest, weights.values())), "MLP tensor IDs")
    weights.update({f"model.layers.0.self_attn.{k}": v for k, v in ATTENTION_SHA256.items()})
    fields(report, mode="layer0_bf16_randn_cuda_events", graph=False, warmup=12, repeats=8,
           seed=SEED, torch=dev["torch"], device=dev["name"], triton=dev["triton"],
           sources=hashes, weights_sha256=weights)
    print("Layer-zero weights, synthetic BF16 activations, CUDA events.")
    seen = {tuple(sorted(s["us"][key] for s in case["samples"]))
            for old in (prior, read("../mma13/micro.json"))
            for case in old["cases"] for key in case["median_us"]}
    for (op, m), row in zip(itertools.product(OPS, LENGTHS), report["cases"], strict=True):
        if op in ("gate", "down"):
            methods = METHODS
            data = reference["storage"][op][0]
        else:
            # Dense and restored cuBLAS calls have no custom tile or Triton metadata.
            methods = ("v14",)
            data = reference["attention_storage"][0 if op == "qkv" else 1]
            fields(data, kind=op)
        fields(row, op=op, length=m, bit_mismatches=dict.fromkeys(METHODS, 0),
               packed_bytes=data["bytes"], side_rows=data["side_rows"],
               tiles={k: tile(op, m, k) for k in methods})
        resources(row, methods)
        timings(row, seen)


def sweep():
    report = read("sweep.json")
    paths = [ROOT / "sweep.py", ROOT / "micro.py", ROOT.parent / "direct12" / "micro.py",
             PACKAGE / "attention13.py", PACKAGE / "attention14.py"]
    hashes = {f"{p.parent.name}/{p.name}": source(p) for p in paths}
    tiles = {"production": [128, 64, 4], "more_warps": [128, 64, 8],
             "half_m": [64, 64, 4], "half_n": [128, 32, 4]}
    weights = {f"model.layers.0.self_attn.{k}": v for k, v in ATTENTION_SHA256.items()}
    fields(report, mode="attention_tile_sweep", length=2033, graph=False, seed=1402033,
           warmup=12, repeats=8, tiles=tiles, sources=hashes, weights_sha256=weights)
    orders = list(itertools.permutations(tiles))
    random.Random(1402033).shuffle(orders)
    for kind, case in zip(("qkv", "o"), report["cases"], strict=True):
        fields(case, op=kind)
        check(set(case["stats"]) == set(tiles), "missing sweep configurations")
        times = {k: [] for k in tiles}
        for order, sample in zip(orders, case["samples"], strict=True):
            fields(sample, order=list(order))
            check(list(sample["us"]) == list(order), "tile timing order")
            for k, us in sample["us"].items():
                check(type(us) in (int, float) and math.isfinite(us) and us > 0, "tile time")
                times[k].append(us)
        for k, info in case["stats"].items():
            fields(info, bit_mismatches=[0] * len(kind), median_us=median(times[k]))
            check(all(type(info[k]) is int for k in ("n_regs", "n_spills", "shared"))
                  and 0 < info["n_regs"] <= 255 and info["n_spills"] >= 0
                  and 0 <= info["shared"] <= 101376, "tile sweep compiler metadata")
            print(f"{kind} {k} spills {info['n_spills']}, median us {info['median_us']:.2f}")


def hip_ops():
    bf, u8, u16, u32, idx = "*bf16", "*u8", "*u16", "*u32", "*i32"
    ops = {}
    for m in LENGTHS:
        for kind in OPS:
            cfg = tile(kind, m, "v14")
            opts = dict(num_warps=cfg["warps"], num_stages=cfg["stages"])
            constants = dict(M=m)
            prefix = "mma"
            if kind != "down":
                opts["enable_fp_fusion"] = False
            if kind == "gate":
                sig = dict(X=bf, W=bf, P=u32, S=u16, U=bf, UP=u32, US=u16, Bad=idx, Y=bf)
            elif kind == "down":
                sig = dict(X=bf, W=bf, P=u32, S=u16, Bad=idx, R=bf, Y=bf)
            else:
                sig = dict(X=bf, W=bf, P=u32, Signs=u16, Bad=idx, BQ=bf, BK=bf, BV=bf,
                           YQ=bf, YK=bf, YV=bf)
                constants["N"] = 4608 if kind == "qkv" else 3584
                prefix = "attention_mm"
            constants.update(A=cfg["tokens_per_cta"], B=cfg["projected_cols_per_cta"])
            ops[f"{prefix}_{kind}_{m}"] = sig, constants, opts
        if m != 2033:
            ops[f"down_merge_{m}"] = dict(P=bf, R=bf, Y=bf), dict(M=m, B=256), dict(num_warps=2)

    opts = dict(num_warps=2, num_stages=1, enable_fp_fusion=False)
    ops["pair_gate"] = (
        dict(X=bf, G=bf, P=u32, Signs=u16, Up=bf, UP=u32, USigns=u16, Bad=idx, Y=bf),
        dict(BM=1, U=2), dict(opts, num_warps=1))
    ops["pair_down"] = (
        dict(X=bf, W=bf, P=u32, Signs=u16, Bad=idx, R=bf, Y=bf),
        dict(K=18944, S=32, BM=2, U=2), opts)
    for kind, n in (("qkv", 4608), ("o", 3584)):
        constants = dict(N=n, K=3584, S=16)
        ops[f"attention_pack_{kind}"] = dict(W=bf, Packed=u32, Signs=u8, Invalid=idx), constants, {}
        ops[f"attention_restore_{kind}"] = (
            dict(W=bf, P=u32, Signs=u8, Bad=idx, Out=u16), dict(constants, T=256), dict(num_warps=4))
        ops[f"attention_mv_{kind}"] = (
            dict(X=bf, W=bf, P=u32, Signs=u8, Bad=idx, B1=bf, B2=bf, B3=bf, Y=bf),
            dict(N=n, T=2), opts)
    return ops


def hip():
    report = read("hip14.json")
    hashes = {f"amd_optimizer.{n}": source(PACKAGE / f"{n}.py") for n in
              ("attention13", "attention14", "decode14", "gemm14", "packed_mlp",
               "qwen_down9", "single11")}
    ops = hip_ops()
    check(len(ops) == 22, "expected 22 HIP stages per architecture")
    pending = set(itertools.product(TARGETS, ops))
    count = len(pending)
    fields(report, mode="offline_hip_compile", component="register14", sources_sha256=hashes,
           triton_version="3.4.0", dtype="bf16", kernel_executed=False, hardware_timings=False,
           total=count, passed=count)
    for row in report["trials"]:
        pair = row["arch"], row["op"]
        check(pair in pending, f"unexpected or repeated HIP trial {pair}")
        pending.remove(pair)
        sig, constants, options = ops[row["op"]]
        fields(row, wave_size=TARGETS[row["arch"]], signature=sig, constants=constants,
               options=options, success=True)
        check(list(row["signature"]) == list(sig) and list(row["constants"]) == list(constants)
              and digest(row["hsaco_sha256"])
              and type(row["hsaco_bytes"]) is int and row["hsaco_bytes"] > 0
              and type(row["shared_bytes"]) is int and row["shared_bytes"] >= 0,
              f"invalid signature order or code object metadata {pair}")
    check(not pending, f"missing HIP trials {pending}")
    print(f"Checked {count} offline HIP compilation records. No AMD execution or hardware timings.")


if __name__ == "__main__":
    ref = launches()
    micro(ref)
    sweep()
    hip()
