"""Check v16 launch samples, layer-zero measurements and offline HIP records."""
import ast
import itertools
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1] / "amd_optimizer"
sys.path.insert(0, str(ROOT.parent))
from mma13.check_extra import SEED, TARGETS, check, digest, fields, source
from register14.check_extra import resources, tile
from register15.check_extra import hip_ops as inherited_ops, timings


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def launches():
    log = read("load.json")
    fields(log, fields=["utilization_pct", "free_MiB", "power_W"], interval_seconds=1,
           limits=dict(max_utilization_pct=15, min_free_MiB=40000, max_power_W=130))
    jobs = {r["job"]: r for r in log["launches"]}
    check(len(log["launches"]) == 7 and set(jobs) == {
        "main", "replica", "direct", "tile", "micro", "direct_repeat", "tile_repeat"},
        "incomplete launch records")
    ref = read("native/main_reuse_memory.json")
    dev = ref["device"]
    fields(dev, name="NVIDIA GeForce RTX 4090", arch="89", backend="cuda", runtime="12.8",
           wave_size=32, torch="2.8.0+cu128", triton="3.4.0")
    cards, identities = {}, {}
    for job, row in jobs.items():
        if job == "micro":
            run = read("micro.json")
            fields(run, device=dev["name"], triton=dev["triton"], torch=dev["torch"])
        else:
            if job in ("main", "replica"):
                run = read(f"native/{job}_reuse_memory.json")
            else:
                arm = job.removesuffix("_repeat")
                label = "inc" if job == arm else "repeat"
                run = read(f"{arm}/main_{label}1.json")
                fields(run, native=arm, new_tokens=1, complete=True)
            fields(run, revision=16, custom="reuse", device=dev, model=ref["model"],
                   storage=ref["storage"], attention_storage=ref["attention_storage"])
        card, visible = row["card"], row["visible"]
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
    for first, second in (("main", "replica"), ("direct", "direct_repeat"), ("tile", "tile_repeat")):
        check(jobs[first]["card"] != jobs[second]["card"], f"expected distinct GPUs for {first}")
    print(f"Checked four pre-launch samples for each of seven jobs on {len(cards)} GPUs.")
    return ref


def configurations():
    # Read the actual launch constants without importing torch or executing the module.
    tree = ast.parse((PACKAGE / "gemm16.py").read_text(encoding="utf-8"))
    cfg = {t.id: ast.literal_eval(s.value) for s in tree.body if isinstance(s, ast.Assign)
           for t in s.targets if isinstance(t, ast.Name)
           and t.id in ("GATE", "DOWN", "GATE_CHUNK", "DOWN_CHUNK", "SHORT_GATE", "SHORT_DOWN")}
    return {k: (cfg[k.upper()], cfg[k.upper() + "_CHUNK"], cfg["SHORT_" + k.upper()])
            for k in ("gate", "down")}


def micro(reference, configs):
    report = read("micro.json")
    paths = [ROOT.parent / name / "micro.py" for name in ("direct12", "register14", "reuse16")]
    paths.extend(PACKAGE / f"{name}.py" for name in
                 ("gemm12", "gemm14", "gemm16", "single11", "qwen_down9", "decode14"))
    hashes = {f"{p.parent.name}/{p.name}": source(p) for p in paths}
    dev = reference["device"]
    prior = read("../direct12/micro.json")
    weights = prior["weights_sha256"]
    check(set(weights) == {f"model.layers.0.mlp.{k}_proj.weight" for k in ("gate", "up", "down")}
          and len(set(weights.values())) == 3 and all(map(digest, weights.values())), "MLP tensor IDs")
    fields(report, mode="layer0_bf16_randn_cuda_events", graph=False, warmup=12, repeats=8,
           seed=SEED, torch=dev["torch"], device=dev["name"], triton=dev["triton"],
           sources=hashes, weights_sha256=weights)
    seen = {tuple(sorted(s["us"][key] for s in case["samples"]))
            for old in (prior, read("../mma13/micro.json"), read("../register14/micro.json"),
                        read("../register15/micro.json"))
            for case in old["cases"] for key in case["median_us"]}
    cases = itertools.product(("gate", "down"), (52, 64, 2033))
    for (op, m), row in zip(cases, report["cases"], strict=True):
        data = reference["storage"][op][0]
        long, chunk, short = configs[op]
        a, b, warps, depth = long if m == 2033 else short
        chosen = dict(tokens_per_cta=a, projected_cols_per_cta=b, warps=warps, stages=depth,
                      m_tiles_per_weight_block=math.ceil(m / a))
        tiles = dict(v12=tile(op, m, "v12"), v15=tile(op, m, "v14"))
        if m == 2033:
            n, k = (18944, 3584) if op == "gate" else (3584, 18944)
            check(depth in (2, 3) and chunk % b == 0 and 0 < chunk < n and n % chunk == 0,
                  f"invalid {op} layout")
            tiles["alternate"] = dict(chosen, stages=5 - depth)
            fields(row, chunk_rows=chunk, unpack_calls=n // chunk,
                   scratch_bytes=(4 if op == "gate" else 2) * chunk * k)
            s = row["stage_resources"]
            fields(s, mma_sync=0)
            check(all(type(s[key]) is int for key in ("n_regs", "n_spills", "shared"))
                  and 0 < s["n_regs"] <= 255 and s["n_spills"] >= 0
                  and 0 <= s["shared"] <= 101376, f"{op} stage metadata")
        else:
            fields(row, unpack_calls=0, scratch_bytes=0)
            check("stage_resources" not in row and "chunk_rows" not in row, "unexpected unpack")
        tiles["v16"] = chosen
        fields(row, op=op, length=m, bit_mismatches=dict.fromkeys(tiles, 0),
               packed_bytes=data["bytes"], side_rows=data["side_rows"], tiles=tiles)
        resources(row, tiles)
        timings(row, tuple(tiles), seen)


def hip(configs):
    report = read("hip16.json")
    hashes = {f"amd_optimizer.{n}": source(PACKAGE / f"{n}.py") for n in
              ("attention13", "attention14", "attention15", "decode14", "gemm14",
               "gemm16", "packed_mlp", "qwen_down9", "single11")}
    for folder in ("register14", "register15", "reuse16"):
        hashes[f"results.{folder}.hipcheck"] = source(ROOT.parent / folder / "hipcheck.py")
    ops = inherited_ops()
    bf = "*bf16"
    for op, ((a, b, warps, depth), chunk, short) in configs.items():
        for m in (52, 64):
            _, constants, options = ops[f"mma_{op}_{m}"]
            constants.update(A=short[0], B=short[1])
            options.update(num_warps=short[2], num_stages=short[3])
        n, k = (18944, 3584) if op == "gate" else (3584, 18944)
        ops[f"stage_{op}_2033"] = (
            dict(W=bf, P="*u32", S="*u16", U=bf, UP="*u32", US="*u16", Bad="*i32", T=bf, start="i32"),
            dict(N=n, K=k, C=chunk, R=16), dict(num_warps=4))
        opts = dict(num_warps=warps, num_stages=depth)
        if op == "gate":
            ops["mma_gate_2033"] = (dict(X=bf, T=bf, Y=bf, start="i32"), dict(C=chunk, A=a, B=b),
                                    dict(opts, enable_fp_fusion=False))
        else:
            ops["mma_down_2033"] = dict(X=bf, T=bf, R=bf, Y=bf, start="i32"), dict(A=a, B=b), opts
    check(len(ops) == 30, "expected 30 HIP stages per architecture")
    pending = set(itertools.product(TARGETS, ops))
    count = len(pending)
    fields(report, mode="offline_hip_compile", component="reuse16", sources_sha256=hashes,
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
    config = configurations()
    micro(launches(), config)
    hip(config)
