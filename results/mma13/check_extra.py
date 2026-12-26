"""Check v13 launch records, layer-zero CUDA samples and offline HIP reports.

Uses only Python 3.10+ stdlib. This checks published records and source files.
Weights, generated code objects and physical GPU identifiers are not distributed.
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
SEED = 1203312
TARGETS = {"gfx942": 64, "gfx950": 64, "gfx1100": 32, "gfx1201": 32}


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check(ok, label):
    if not ok:
        raise ValueError(label)


def fields(row, **expected):
    for key, value in expected.items():
        # JSON distinguishes false from zero, even inside nested maps.
        check(json.dumps(row[key], sort_keys=True, allow_nan=False)
              == json.dumps(value, sort_keys=True, allow_nan=False), f"unexpected {key}")


def source(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def digest(value):
    return (isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)
            and value != hashlib.sha256(b"").hexdigest())


def launches():
    report = read("load.json")
    fields(report, fields=["utilization_pct", "free_MiB", "power_W"], interval_seconds=1,
           limits=dict(max_utilization_pct=5, min_free_MiB=45500, max_power_W=115))
    jobs = {row["job"]: row for row in report["launches"]}
    check(len(report["launches"]) == 5 and set(jobs) == {"main", "replica", "direct", "micro", "reuse"},
          "incomplete launch records")
    reference = read("direct/main_inc1.json")
    fields(reference, revision=13, native="direct", custom="mma", card="7",
           new_tokens=1, complete=True)
    for job, row in jobs.items():
        run = read(f"native/{job}_mma_memory.json") if job in ("main", "replica") else reference
        fields(run, revision=13, custom="mma", device=reference["device"])
        fields(row, launched=True, card=int(run["card"]), visible=run["visible"])
        check(digest(row["visible"]) and len(row["samples"]) == 4, f"{job} identity or sample count")
        for util, free, watts in row["samples"]:
            check(all(type(x) in (int, float) for x in (util, free, watts))
                  and 0 <= util <= 5 and 45500 <= free <= run["device"]["memory_bytes"] / 2**20
                  and 0 < watts <= 115, f"{job} load at launch")
    for key in ("card", "visible"):
        check(len({row[key] for row in jobs.values()}) == 3, f"expected three GPUs by {key}")
    print("Checked four pre-launch samples for each of five jobs.")
    return reference


def tile(kind, m, method):
    a, b, warps = 64, (16 if kind == "gate" else 32), 2
    if m == 2033:
        a = 256 if method == "v13" else 128
        b *= 2 if method == "v12" else 1
        warps = 4
    return dict(tokens_per_cta=a, projected_cols_per_cta=b, warps=warps, stages=1,
                m_tiles_per_weight_block=math.ceil(m / a))


def micro(reference):
    report = read("micro.json")
    paths = [ROOT / "micro.py", ROOT.parent / "direct12" / "micro.py"]
    paths.extend(PACKAGE / f"{name}.py" for name in
                 ("gemm12", "gemm13", "layout13", "single11", "qwen_down9"))
    hashes = {f"{p.parent.name}/{p.name}": source(p) for p in paths}
    dev = reference["device"]
    weights = read("../direct12/micro.json")["weights_sha256"]
    check(set(weights) == {f"model.layers.0.mlp.{k}_proj.weight" for k in ("gate", "up", "down")}
          and len(set(weights.values())) == 3 and all(map(digest, weights.values())), "weight IDs")
    fields(report, mode="layer0_bf16_randn_cuda_events", graph=False, warmup=12, repeats=8,
           seed=SEED, card=reference["card"], torch=dev["torch"], device=dev["name"],
           triton="3.4.0", sources=hashes, weights_sha256=weights)
    print("Layer-zero weights, synthetic BF16 activations, CUDA events.")
    for (op, m), row in zip(itertools.product(("gate", "down"), LENGTHS), report["cases"], strict=True):
        methods = ("v12", "v13", "v13_m128") if m == 2033 else ("v12", "v13")
        data = reference["storage"][op][0]
        fields(row, op=op, length=m, bit_mismatches=dict.fromkeys(methods, 0),
               packed_bytes=data["bytes"], side_rows=data["side_rows"],
               tiles={k: tile(op, m, k) for k in methods})
        orders = list(itertools.permutations(methods))
        orders *= 24 // len(orders)
        random.Random(SEED + m).shuffle(orders)
        times = []
        for order, sample in zip(orders, row["samples"], strict=True):
            fields(sample, order=list(order))
            us = sample["us"]
            check(set(us) == set(methods) and all(type(v) in (int, float) and math.isfinite(v)
                  and v > 0 for v in us.values()), f"{op} {m} event timings")
            times.append(us)
        medians = {k: median(s[k] for s in times) for k in methods}
        gains = {k: median(100 * (1 - s["v13"] / s[k]) for s in times)
                 for k in methods if k != "v13"}
        fields(row, median_us=medians, v13_paired_reduction_pct=gains)
        print(f"{op:4} {m:4} median us " + ", ".join(f"{k} {v:.2f}" for k, v in medians.items())
              + ", v13 paired reduction " + ", ".join(f"vs {k} {v:+.2f}%" for k, v in gains.items()))


def reuse(reference):
    """Verify the separate 2033-token sweep, including its two untimed resource failures."""
    report = read("reuse.json")
    paths = (ROOT / "reuse.py", ROOT.parent / "direct12" / "micro.py",
             PACKAGE / "gemm13.py", PACKAGE / "layout13.py", ROOT / "once.py")
    dev = reference["device"]
    fields(report, mode="layer0_tile_sweep", graph=False, length=2033, repeats=8,
           seed=130256, card=reference["card"], torch=dev["torch"], device=dev["name"],
           triton="3.4.0", sources={p.name: source(p) for p in paths},
           weights_sha256=read("../direct12/micro.json")["weights_sha256"])
    configs = ((256, 32, 4), (512, 32, 8), (512, 16, 4), (1024, 16, 8), (2048, 16, 16))
    probes = [(a, c, w, False) for a, c, w in configs]
    probes.extend((2048, 16, w, True) for w in (16, 32))
    for op, case in zip(("gate", "down"), report["cases"], strict=True):
        fields(case, op=op)
        timings = {}
        for i, (cfg, row) in enumerate(zip(probes, case["configs"], strict=True)):
            a, cols, warps, reverse = cfg
            width = cols // 2 if op == "gate" else cols
            fields(row, tokens=a, width=width, warps=warps, m_tiles=math.ceil(2033 / a),
                   reverse=reverse)
            if a == 2048 and not reverse:
                fields(row, status="resource_limit", resource="shared memory",
                       required=132096, limit=101376)
                check(set(row) == {"tokens", "width", "warps", "m_tiles", "status", "reverse",
                                   "resource", "required", "limit"}, f"{op} untimed resource failure")
                continue
            fields(row, status="ok", bit_mismatches=0)
            check(all(type(row[k]) is int for k in ("n_regs", "n_spills", "shared"))
                  and 0 < row["n_regs"] <= 255 and row["n_spills"] >= 0
                  and 0 < row["shared"] <= 101376, f"{op} config {i} compiler metadata")
            timings[i] = []

        rng = random.Random(report["seed"])
        check(len(case["samples"]) == 8, f"{op} sweep sample count")
        for trial in case["samples"]:
            order = list(timings)
            rng.shuffle(order)
            for i, sample in zip(order, trial, strict=True):
                fields(sample, index=i)
                us = sample["us"]
                check(type(us) in (int, float) and math.isfinite(us) and us > 0,
                      f"{op} config {i} event timing")
                timings[i].append(us)
        for i, times in timings.items():
            row = case["configs"][i]
            fields(row, median_us=median(times))
            print(f"{op:4} {row['tokens']}x{row['width']} {row['warps']} warps reverse={row['reverse']} median us {median(times):.2f}")
        print(f"{op:4} 2048 tokens, original order exceeded shared memory (132096 > 101376 bytes), untimed.")


def hip_ops():
    bf, u8, u16, u32, idx = "*bf16", "*u8", "*u16", "*u32", "*i32"
    ops = {}
    for m in LENGTHS:
        for kind in ("gate", "down"):
            cfg = tile(kind, m, "v13")
            opts = dict(num_warps=cfg["warps"], num_stages=1)
            if kind == "gate":
                sig = dict(X=bf, W=bf, P=u16, S=u16, U=bf, UP=u16, US=u16, Bad=idx, Y=bf)
                opts["enable_fp_fusion"] = False
            else:
                sig = dict(X=bf, W=bf, P=u16, S=u16, Bad=idx, R=bf, Y=bf)
            constants = dict(M=m, A=cfg["tokens_per_cta"], B=cfg["projected_cols_per_cta"])
            ops[f"mma_{kind}_{m}"] = sig, constants, opts
        if m != 2033:
            ops[f"down_merge_{m}"] = dict(P=bf, R=bf, Y=bf), dict(M=m, B=256), dict(num_warps=2)

    pack = dict(W=bf, P=u16, S=u8, Bad=idx)
    for kind, n, k in (("gate", 18944, 3584), ("down", 3584, 18944)):
        ops[f"stripe_pack_{kind}"] = pack, dict(N=n, K=k), dict(num_warps=4)
        ops[f"stripe_restore_{kind}"] = dict(pack, Out=u16), dict(N=n, K=k, T=256), dict(num_warps=4)
    opts = dict(num_warps=2, num_stages=1, enable_fp_fusion=False)
    ops["stripe_gate"] = (
        dict(X=bf, G=bf, P=u16, Tail=u8, Up=bf, UP=u16, UTail=u8, Bad=idx, Y=bf),
        dict(BM=1, U=2), dict(opts, num_warps=1))
    ops["stripe_down"] = (
        dict(X=bf, W=bf, P=u16, Tail=u8, Bad=idx, R=bf, Y=bf),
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
    report = read("hip13.json")
    hashes = {f"amd_optimizer.{n}": source(PACKAGE / f"{n}.py") for n in
              ("attention13", "gemm13", "layout13", "packed_mlp", "qwen_down9", "single11")}
    ops = hip_ops()
    pending = set(itertools.product(TARGETS, ops))
    count = len(pending)
    fields(report, mode="offline_hip_compile", component="mma13", sources_sha256=hashes,
           triton_version="3.4.0", dtype="bf16", kernel_executed=False, hardware_timings=False,
           total=count, passed=count)
    for row in report["trials"]:
        pair = row["arch"], row["op"]
        check(pair in pending, f"unexpected or repeated HIP trial {pair}")
        pending.remove(pair)
        sig, constants, options = ops[row["op"]]
        fields(row, wave_size=TARGETS[row["arch"]], signature=sig, constants=constants,
               options=options, success=True)
        check(list(row["signature"]) == list(sig) and digest(row["hsaco_sha256"])
              and type(row["hsaco_bytes"]) is int and row["hsaco_bytes"] > 0
              and type(row["shared_bytes"]) is int and row["shared_bytes"] >= 0,
              f"invalid signature order or code object metadata {pair}")
    check(not pending, f"missing HIP trials {pending}")
    print(f"Checked {count} offline HIP compilation records. No AMD execution or hardware timings.")


if __name__ == "__main__":
    ref = launches()
    micro(ref)
    reuse(ref)
    hip()
