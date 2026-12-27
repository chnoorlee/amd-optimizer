"""Verify v15 launch, layer-zero CUDA and offline HIP evidence with Python 3.10+.

This checks archived records and source hashes without running GPU kernels.
Use verify.py separately for the full model comparisons.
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
from mma13.check_extra import LENGTHS, SEED, TARGETS, check, digest, fields, source
from register14 import check_extra as previous


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def launches():
    log = read("load.json")
    fields(log, fields=["utilization_pct", "free_MiB", "power_W"], interval_seconds=1,
           limits=dict(max_utilization_pct=15, min_free_MiB=40000, max_power_W=130))
    fields(log, sweep_min_free_MiB=30000)
    jobs = {row["job"]: row for row in log["launches"]}
    check(len(log["launches"]) == 9 and set(jobs) == {
        "main", "replica", "direct", "register", "micro", "sweep", "mlp_sweep",
        "direct_repeat", "register_repeat"}, "incomplete launch records")
    reference = read("native/main_tile_memory.json")
    dev = reference["device"]
    fields(dev, name="NVIDIA GeForce RTX 4090", arch="89", backend="cuda", runtime="12.8",
           wave_size=32, torch="2.8.0+cu128", triton="3.4.0")
    cards, identities = {}, {}
    for job, row in jobs.items():
        if job in ("micro", "sweep", "mlp_sweep"):
            run = read(f"{job}.json")
            fields(run, device=dev["name"], triton=dev["triton"], torch=dev["torch"])
        else:
            if job in ("main", "replica"):
                run = read(f"native/{job}_tile_memory.json")
            else:
                arm = job.removesuffix("_repeat")
                label = "inc" if job == arm else "repeat"
                run = read(f"{arm}/main_{label}1.json")
                fields(run, native=arm, new_tokens=1, complete=True)
            fields(run, revision=15, custom="tile", device=dev, model=reference["model"],
                   storage=reference["storage"], attention_storage=reference["attention_storage"])
        card, visible = row["card"], row["visible"]
        check(type(card) is int and card >= 0 and digest(visible), f"{job} identity")
        fields(row, launched=True)
        fields(run, card=str(card), visible=visible)
        check(cards.setdefault(card, visible) == visible and identities.setdefault(visible, card) == card,
              f"{job} inconsistent GPU identity")
        check(len(row["samples"]) == 4, f"{job} sample count")
        min_free = log["sweep_min_free_MiB"] if job.endswith("sweep") else 40000
        for util, free, watts in row["samples"]:
            check(all(type(x) in (int, float) for x in (util, free, watts))
                  and 0 <= util <= 15 and min_free <= free <= dev["memory_bytes"] / 2**20
                  and 0 < watts <= 130, f"{job} load at launch")
    check(jobs["main"]["card"] != jobs["replica"]["card"], "expected distinct native GPUs")
    for arm in ("direct", "register"):
        check(jobs[arm]["card"] != jobs[arm + "_repeat"]["card"], f"expected distinct GPUs for {arm}")
    print(f"Checked four pre-launch samples for each of nine jobs on {len(cards)} GPUs.")
    return reference


def attention_tile(op, m, side_rows):
    # Q/O keep their v14 tiles. K/V use half as many tokens on the long prompt.
    tile = previous.tile(op, m, "v14")
    b = tile["projected_cols_per_cta"]
    grid = tile["m_tiles_per_weight_block"] * (3584 // b)
    if op == "qkv":
        kv = 64 if m == 2033 else 32
        count = math.ceil(m / kv)
        tile.update(kv_tokens_per_cta=kv, kv_m_tiles_per_weight_block=count)
        grid += count * (1024 // b)
    return dict(tile, grid_ctas=grid, has_side=bool(side_rows))


def timings(row, methods, seen):
    op, m = row["op"], row["length"]
    orders = list(itertools.permutations(methods))
    orders *= 24 // len(orders)
    random.Random(SEED + m).shuffle(orders)
    times = {name: [] for name in methods}
    for order, sample in zip(orders, row["samples"], strict=True):
        fields(sample, order=list(order))
        us = sample["us"]
        check(list(us) == list(order) and all(type(v) in (int, float) and math.isfinite(v)
              and v > 0 for v in us.values()), f"{op} {m} event timings")
        for name, value in us.items():
            times[name].append(value)
    for name, values in times.items():
        series = tuple(sorted(values))
        check(series not in seen, f"copied {op} {m} {name} timings")
        seen.add(series)
    candidate = methods[-1]
    medians = {k: median(v) for k, v in times.items()}
    gains = {k: median(100 * (1 - a / b) for a, b in zip(times[candidate], times[k], strict=True))
             for k in methods[:-1]}
    fields(row, median_us=medians, **{f"{candidate}_paired_reduction_pct": gains})
    print(f"{op:4} {m:4} median us " + ", ".join(f"{k} {v:.2f}" for k, v in medians.items())
          + f", {candidate} paired reduction " + ", ".join(f"vs {k} {v:+.2f}%" for k, v in gains.items()))


def micro(reference):
    report = read("micro.json")
    paths = [ROOT.parent / folder / "micro.py" for folder in ("direct12", "register14", "register15")]
    paths.extend(PACKAGE / f"{name}.py" for name in
                 ("gemm12", "gemm14", "single11", "qwen_down9", "decode14",
                  "attention13", "attention14", "attention15"))
    hashes = {f"{p.parent.name}/{p.name}": source(p) for p in paths}
    dev = reference["device"]
    prior = read("../direct12/micro.json")
    weights = prior["weights_sha256"].copy()
    check(set(weights) == {f"model.layers.0.mlp.{k}_proj.weight" for k in ("gate", "up", "down")}
          and len(set(weights.values())) == 3 and all(map(digest, weights.values())), "MLP tensor IDs")
    weights.update({f"model.layers.0.self_attn.{k}": v for k, v in previous.ATTENTION_SHA256.items()})
    fields(report, mode="layer0_bf16_randn_cuda_events", graph=False, warmup=12, repeats=8,
           seed=SEED, torch=dev["torch"], device=dev["name"], triton=dev["triton"],
           sources=hashes, weights_sha256=weights)
    print("Layer-zero weights, synthetic BF16 activations, CUDA events. MLP uses v14 for both versions.")
    seen = {tuple(sorted(s["us"][key] for s in case["samples"]))
            for old in (prior, read("../mma13/micro.json"), read("../register14/micro.json"))
            for case in old["cases"] for key in case["median_us"]}
    for (op, m), row in zip(itertools.product(previous.OPS, LENGTHS), report["cases"], strict=True):
        if op in ("gate", "down"):
            data = reference["storage"][op][0]
            methods = ("v12", "v14")
            tiles = {k: previous.tile(op, m, k) for k in methods}
        else:
            data = reference["attention_storage"][0 if op == "qkv" else 1]
            fields(data, kind=op)
            methods = ("v12", "v14", "v15")
            # The native v12 attention projections have no Triton metadata.
            tiles = {"v14": previous.tile(op, m, "v14"),
                     "v15": attention_tile(op, m, data["side_rows"])}
        fields(row, op=op, length=m, bit_mismatches=dict.fromkeys(methods, 0),
               packed_bytes=data["bytes"], side_rows=data["side_rows"], tiles=tiles)
        previous.resources(row, tiles)
        timings(row, methods, seen)


def hip_ops():
    ops = previous.hip_ops()
    for kind, m in itertools.product(("qkv", "o"), LENGTHS):
        name = f"attention_mm_{kind}_{m}"
        signature, constants, options = ops.pop(name)
        for suffix, has in (("clean", False), ("mixed", True)):
            ops[f"{name}_{suffix}"] = signature, dict(constants, HAS=has), options
    return ops


def hip():
    report = read("hip15.json")
    hashes = {f"amd_optimizer.{n}": source(PACKAGE / f"{n}.py") for n in
              ("attention13", "attention14", "attention15", "decode14", "gemm14",
               "packed_mlp", "qwen_down9", "single11")}
    hashes["results.register14.hipcheck"] = source(ROOT.parent / "register14" / "hipcheck.py")
    ops = hip_ops()
    check(len(ops) == 28, "expected 28 HIP stages per architecture")
    pending = set(itertools.product(TARGETS, ops))
    count = len(pending)
    fields(report, mode="offline_hip_compile", component="register15", sources_sha256=hashes,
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


def sweep(mlp=False):
    name = "mlp_sweep" if mlp else "sweep"
    report = read(name + ".json")
    paths = [ROOT / (name + ".py"), ROOT.parent / "register14" / "micro.py",
             ROOT.parent / "direct12" / "micro.py"]
    ops = ("gate", "down") if mlp else ("qkv", "o")
    options = {"production": [4, 1], "pipeline": [4, 2],
               "more_warps": [8, 1], "both": [8, 2]}
    if mlp:
        paths.extend([PACKAGE / "decode14.py", PACKAGE / "gemm14.py"])
        weights = read("../direct12/micro.json")["weights_sha256"]
        seed = 1512033
        fields(report, mode="mlp_pipeline_sweep", options=options)
    else:
        paths.extend([PACKAGE / "attention13.py", PACKAGE / "attention15.py"])
        weights = {f"model.layers.0.self_attn.{k}": v for k, v in previous.ATTENTION_SHA256.items()}
        seed = 1502033
        fields(report, mode="attention_pipeline_sweep",
               tiles={k: [128, 64, *v] for k, v in options.items()})
    hashes = {f"{p.parent.name}/{p.name}": source(p) for p in paths}
    fields(report, length=2033, graph=False, seed=seed, warmup=12, repeats=8,
           sources=hashes, weights_sha256=weights)
    seen = set()
    for kind, case in zip(ops, report["cases"], strict=True):
        fields(case, op=kind)
        rejected = case["rejected"] if mlp else {}
        if mlp:
            limit = dict(shared_bytes=147456, limit_bytes=101376)
            fields(case, tile=[256, 16] if kind == "gate" else [128, 64],
                   rejected={"pipeline": limit, "both": limit} if kind == "gate" else {})
        tiles = [k for k in options if k not in rejected]
        check(set(case["stats"]) == set(tiles), "missing sweep configurations")
        orders = list(itertools.permutations(tiles))
        orders *= 24 // len(orders)
        random.Random(seed).shuffle(orders)
        times = {k: [] for k in tiles}
        for order, sample in zip(orders, case["samples"], strict=True):
            fields(sample, order=list(order))
            check(list(sample["us"]) == list(order), "tile timing order")
            for k, us in sample["us"].items():
                check(type(us) in (int, float) and math.isfinite(us) and us > 0, "tile time")
                times[k].append(us)
        for k, info in case["stats"].items():
            series = tuple(sorted(times[k]))
            check(series not in seen, f"copied {kind} {k} sweep timings")
            seen.add(series)
            fields(info, bit_mismatches=0 if mlp else [0] * len(kind), median_us=median(times[k]))
            check(all(type(info[k]) is int for k in ("n_regs", "n_spills", "shared"))
                  and 0 < info["n_regs"] <= 255 and info["n_spills"] >= 0
                  and 0 <= info["shared"] <= 101376, "tile sweep compiler metadata")
            print(f"{kind} {k} spills {info['n_spills']}, median us {info['median_us']:.2f}")


if __name__ == "__main__":
    micro(launches())
    sweep()
    sweep(mlp=True)
    hip()
