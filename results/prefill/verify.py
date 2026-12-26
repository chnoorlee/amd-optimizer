"""Recompute the v9 report using only Python 3.10+ and the bundled source.

This checks saved timings, outputs, hashes and traces. Timed calls retain
match flags. Full raw-logit hashes come from separate untimed passes.
"""

import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1] / "amd_optimizer"
sys.path.insert(0, str(PACKAGE.parent))
from amd_optimizer.paired import summarize


CARDS = {"main": "5", "replica": "3", "ablation": "7"}
GPU = "NVIDIA GeForce RTX 4090"
MODEL = dict(
    architecture="Qwen2ForCausalLM", layers=28, hidden=3584, inner=18944,
    weights_sha256="3d90d023dec1656fac2fdf95d57a3511086f1c164dcde441e4720f63092672d2",
    config_sha256="9a3f59b9adea9843584ccae0748538d5f571b5368487c2a98a1232576d34e320",
)
# Token count with chat template, SHA-256 of the untemplated UTF-8 prompt.
TASKS = {
    "zh": (52, "105392e0d92ceaeb904ba8761173b2f246ff4ea45e8814f695d99ba4068670c1"),
    "en": (64, "1b9371a0d524961d5811eac50b0ab60dff1833dc20e4ece85255cbd223816c13"),
    "logs": (2033, "02b760e4a63d1fcf89a22e034c87c220f26199647e87379e1a2d9985668a0451"),
}
EXTRA = {
    "rewrite": (56, "4baa5c02a28a5560d67ceef356531e256a4e4c1ffa0c190ef003b21c4ea1f74d"),
    "code": (47, "4dafe2bc22d3d8b64fbaed4454c725b7dafe6367c193cf81f8fbbd3b48d85229"),
    "math": (66, "b6bdb7ff014f46d0e95727b90a306184b60ed72d0b9b228828c944b4f96d9e47"),
    "unicode": (61, "6881211080e3072f53c7feb611c91ff2210c5be77613731c19a81f5bd756fc6d"),
    "story": (222, "f93bb825f0b21aaa4fc01ceca37e3d3ff06fe7ee5ee34e138d58849547b5def3"),
    "long_table": (3829, "b8cdcc303077256aaf730e938a974795d993769c56d4396767f3f68272fc72ce"),
}
MAIN = {
    **{f"stock{n}": ("full", "stock", n, -1) for n in (1, 24, 48)},
    "extra": ("full", "stock", 64, 0),
    **{f"{n}{r}": ("full", "lean_dispatch", n, 12) for n in (24, 48) for r in "ab"},
    "first": ("full", "lean_dispatch", 1, 12),
    "profile": ("full", "lean_dispatch", 8, -2),
}
ABLATION = dict(
    gate=("gate9", "read", 24, 12), down=("down9", "gate9", 24, 12),
    head=("full", "down9", 24, 12), forced=("all9", "full", 24, 12),
    inc24=("full", "read", 24, 12), inc48=("full", "read", 48, 12),
    profile=("full", "read", 8, -2),
)
THRESHOLDS = ("median_gain_pct", "median_ratio_gain_pct", "ci_low_pct",
              "native_first_gain_pct", "custom_first_gain_pct")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fields(row, **expected):
    for key, value in expected.items():
        check(row[key] == value and type(row[key]) is type(value), f"unexpected {key}")


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def digest(value):
    return re.fullmatch("[a-f0-9]{64}", value) is not None


def file_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def source_sha256():
    # Same manifest as chat_validation.source_sha256, without importing torch.
    inputs = [
        *PACKAGE.glob("qwen*.py"),
        *(PACKAGE / f"{n}.py" for n in ("chat", "chat_validation", "eager", "paired", "bench")),
    ]
    payload = "".join(f"{path.name} {file_hash(path)}\n" for path in sorted(inputs))
    return hashlib.sha256(payload.encode()).hexdigest()


def reports(source):
    return suite(read, 9, dict(source_sha256=source), MAIN, ABLATION)


def suite(reader, revision, fingerprints, main_jobs, ablation_jobs):
    """Verify report identities and the jobs manifest shared by v9 and v10."""
    jobs = reader("jobs.json")
    check(jobs.keys() == CARDS.keys(), "missing benchmark suite")
    devices = {}
    seeds = set()
    for prefix, card in CARDS.items():
        expected = dict(ablation_jobs if prefix == "ablation" else main_jobs)
        for spec in jobs[prefix].split():
            # v10 always tests packed as the candidate, omitted from its CLI.
            job = "packed," + spec if revision == 10 else spec
            alt, ref, count, pairs, seed, label = job.split(",")
            n, k, seed = int(count), int(pairs), int(seed)
            check(expected.pop(label) == (alt, ref, n, k), spec)
            if k > 0:
                used = set(range(seed, seed + len(TASKS)))
                check(not seeds.intersection(used), "duplicate case seed")
                seeds.update(used)
            else:
                check(seed == 0, "unexpected validation seed")
            path = f"{prefix}_{label}.json"
            data = reader(path)
            fields(data, revision=revision, **fingerprints, model=MODEL, card=card,
                   compile=False, graph=False, complete=True, precision="bf16", batch=1,
                   greedy=True, cache="dynamic", generation="GenerationMixin._sample",
                   new_tokens=n, native=ref, custom=alt, pairs=k, seed=seed,
                   transformers="5.27.1", kernels="0.19.3")
            fields(data["device"], name=GPU, arch="89", backend="cuda", runtime="12.8",
                   wave_size=32, torch="2.8.0+cu128", triton="3.4.0")
            device = data["visible"]
            check(digest(device) and device != hashlib.sha256(b"").hexdigest()
                  and devices.setdefault(card, device) == device, f"{path} device changed")
            yield path, data
        check(not expected, f"missing {prefix} jobs: {list(expected)}")
    check(len(set(devices.values())) == 3, "expected three separate GPUs")


def positive(ms):
    return type(ms) in (int, float) and math.isfinite(ms) and ms > 0


def row_check(row, variant, m, n, timed=False):
    active = variant not in ("stock", "lean_dispatch")
    steps = 28 * (n - 1)
    gate = (variant in ("gate9", "down9", "full", "all9", "compact", "packed")
            and m in (52, 64, 2033))
    down = gate and variant in ("down9", "full", "all9") and (m != 2033 or variant == "all9")
    fields(row,
           layer_calls=28 * n if variant != "stock" else 0,
           decode_calls=steps if variant != "stock" else 0,
           rope_calls=28 * n if active else 0, norm_calls=57 * n if active else 0,
           norm7_calls=57 * (n - 1) if active else 0, square_calls=0,
           swiglu_calls=28 if active else 0, gemv_calls=steps if active else 0,
           gateup_calls=steps if active else 0, down_calls=steps if active else 0,
           out_calls=steps if active else 0, rope_kv_calls=steps if active else 0,
           gqa_calls=steps if active else 0, read_calls=steps if active else 0,
           head_calls=n if active else 0, argmax_calls=n if active else 0,
           prefill_gate_calls=28 if gate else 0, prefill_down_calls=28 if down else 0,
           packed_calls=n if variant in ("full", "all9", "compact", "packed") else 0)
    check(positive(row["total_ms"]), "invalid latency")
    if timed:
        fields(row, matched=True)
        return
    fields(row, input_length=m)
    check(len(row["ids"]) == n and all(type(i) is int and 0 <= i < 152064 for i in row["ids"]),
          "bad token sequence")
    check(isinstance(row["text"], str), "missing decoded text")
    return row["ids"], row["text"]


def exact(case, report, m, stock):
    n, k = report["new_tokens"], report["pairs"]
    if k <= 0:
        fields(case, shape=[n, 152064], dtype="torch.float32", exact=True)
        a, b = "native", "custom"
    else:
        fields(case, valid=True)
        a, b = "reference", "replacement"
    x = row_check(case[a], report["native"], m, n)
    y = row_check(case[b], report["custom"], m, n)
    check(x == y, "output differs between arms")
    fields(case["logits"], valid=True, max_abs=0.0, max_peak_ratio=0.0, max_relative_l2=0.0)
    left, right = case["logits_sha256"]
    check(digest(left) and left == right, "raw logit hashes differ")
    key = case["task"], n
    if report["native"] == "stock":
        stock.setdefault(key, (x, left))
    check(stock[key] == (x, left), "output or raw logit hash differs from stock")


def timing(case, report, m, offset):
    n, k = report["new_tokens"], report["pairs"]
    orders = ["native", "custom"] * (k // 2)
    random.Random(report["seed"] + offset).shuffle(orders)
    pairs = []
    for order, sample in zip(orders, case["samples"], strict=True):
        fields(sample, first=order)
        for arm in ("native", "custom"):
            row_check(sample[arm], report[arm], m, n, timed=True)
        pairs.append(dict(first=order, native=sample["native"]["total_ms"],
                          custom=sample["custom"]["total_ms"]))
    stats = summarize(pairs)
    fields(case["timing"], **stats)
    passed = (report["native"] == "lean_dispatch" and stats["stable"]
              and min(stats[key] for key in THRESHOLDS) >= 60)
    fields(case, stable_positive=stats["stable"], meets_60=passed)
    return passed


def profile(report, stock):
    n = report["new_tokens"]
    steps = 28 * (n - 1)
    outputs = {}
    expected = [(task, arm) for task in ("zh", "logs") for arm in (False, True)]
    for (task, arm), case in zip(expected, report["cases"], strict=True):
        fields(case, task=task, custom=arm, valid=True)
        variant = report["custom" if arm else "native"]
        output = row_check(case["output"], variant, TASKS[task][0], n)
        check(output[0] == stock[task, 24][0][0][:n], "profile tokens differ from stock")
        check(outputs.setdefault(task, output) == output, "profile outputs differ between arms")
        runtime = case["runtime"]
        launches = sum(v for k, v in runtime.items() if "launchkernel" in k.lower())
        check(launches > 0 and all(type(v) is int and v > 0 for v in runtime.values())
              and not any("graph" in k.lower() for k in runtime), "runtime launch evidence")
        counts = case["kernels"]
        check(sum(counts.values()) >= launches, f"truncated {task} {variant} GPU trace")
        check(counts.keys() == case["gpu_us"].keys()
              and all(type(v) is int and v > 0 for v in counts.values()), "invalid kernel trace")
        check(all(math.isfinite(v) and v >= 0 for v in case["gpu_us"].values()),
              "invalid GPU activity duration")
        wanted = {}
        if variant in ("full", "read", "packed"):
            wanted.update(_norm=57, _norm7=57 * (n - 1), _qkv=steps, _rotate=28,
                          _gateup=steps, _project=2 * steps, _head_merge=n, _gqa=steps)
            if task == "logs":
                wanted["_merge"] = steps
            if variant in ("full", "packed"):
                wanted.update(_head9=n, _prefill_gate=28)
                if variant == "packed":
                    # Packed Gate-Up and Down. Attention output still uses _project.
                    del wanted["_gateup"]
                    wanted.update(_packed_gateup=steps, _packed_project=steps, _project=steps)
                elif task == "zh":
                    wanted.update(_down9_split=28, _down9_merge=28)
            else:
                wanted.update(_head=n, _swiglu=28)
        observed = {k: v for k, v in counts.items() if k.startswith("_")}
        check(wanted == observed, f"unexpected {task} {variant} profile: {observed}")


def hip(digests):
    stages = {
        "lm_pack": (dict(N=152064), {}),
        "lm_head": (dict(N=152064, B=8, U=1, EOS0=151645, EOS1=151643),
                    dict(num_warps=4, num_stages=1, enable_fp_fusion=False)),
        "gate_up_2033": (dict(M=2033, A=128, B=32, C=32, D=2, GROUP=8),
                         dict(num_warps=4, num_stages=2, enable_fp_fusion=False)),
        "down_2033": (dict(M=2033, A=128, B=64, G=8), dict(num_warps=4, num_stages=3)),
    }
    for m in (52, 64):
        stages[f"gate_up_{m}"] = (dict(M=m, A=64, B=32, C=64, D=1, GROUP=8),
                                  dict(num_warps=4, num_stages=5, enable_fp_fusion=False))
        stages[f"down_split_{m}"] = (dict(M=m, A=64, B=32), dict(num_warps=2, num_stages=5))
        stages[f"down_merge_{m}"] = (dict(M=m, B=256), dict(num_warps=2))
    hip_trials(read("hipcheck.json"), "qwen_prefill9", digests, stages)


def hip_trials(data, component, digests, stages):
    targets = {"gfx942": 64, "gfx950": 64, "gfx1100": 32, "gfx1201": 32}
    remaining = {(arch, stage) for arch in targets for stage in stages}
    fields(data, mode="offline_hip_compile", component=component, kernel_executed=False,
           hardware_timings=False, sources_sha256=digests, triton_version="3.4.0",
           dtype="bf16", passed=len(remaining), total=len(remaining))
    for trial in data["trials"]:
        arch, op = trial["arch"], trial["op"]
        check((arch, op) in remaining, f"duplicate or unexpected HIP trial {arch} {op}")
        remaining.remove((arch, op))
        constants, options = stages[op]
        fields(trial, success=True, wave_size=targets[arch], constants=constants, options=options)
        check(type(trial["hsaco_bytes"]) is int and trial["hsaco_bytes"] > 0
              and type(trial["shared_bytes"]) is int and trial["shared_bytes"] >= 0
              and digest(trial["hsaco_sha256"]), "bad HIP object")
    check(not remaining, "incomplete HIP checks")


def micro():
    digests = {}
    for name, module in (("gate9", "qwen_prefill9"), ("down9", "qwen_down9"),
                         ("head9", "qwen_head9")):
        source = file_hash(PACKAGE / f"{module}.py")
        digests[f"amd_optimizer.{module}"] = source
        data = read(f"{name}.json")
        fields(data, source_sha256=source, graph=False, torch="2.8.0+cu128", triton="3.4.0")
        if name == "head9":
            micro_head(data)
            continue
        fields(data, device=GPU, seed=5203309, mode="random_bf16_cuda_events")
        for m, result in zip((52, 64, 2033), data["results"], strict=True):
            fields(result, length=m, mismatched_elements=[0, 0, 0], scales=[0.125, 1., 8.],
                   repeats=20)
            order = [True, False] * 6
            random.Random(482 + m).shuffle(order)
            pairs = result["pairs"]
            for first, row in zip(order, pairs, strict=True):
                fields(row, custom_first=first)
                check(positive(row["native_us"]) and positive(row["candidate_us"]), name)
            gains = [100 * (1 - p["candidate_us"] / p["native_us"]) for p in pairs]
            fields(result, native_us=median(p["native_us"] for p in pairs),
                   candidate_us=median(p["candidate_us"] for p in pairs),
                   median_gain_pct=median(gains))
    hip(digests)


def micro_head(data):
    elems = 152064 * 3584
    fields(data, mode="projection_with_local_selection", complete=True, card="7", gpu=GPU,
           seed=90217, repeats=20, dtype="torch.bfloat16", shape=[152064, 3584],
           checkpoint="Qwen2.5-7B-Instruct", tile=[16, 8, 4, 8, 2], original_bytes=2 * elems,
           additional_bytes=13 * elems // 8 + 4 * 152064, fallback_rows=15, fallback_tiles=15)
    check(positive(data["setup_wall_ms"]) and len(data["checks"]) == 32, "head setup/checks")
    for row in data["checks"]:
        fields(row, mismatches=[0, 0], selection_equal=True)
    order = ["v8", "v9"] * 20
    random.Random(data["seed"]).shuffle(order)
    samples = data["samples"]
    for first, row in zip(order, samples, strict=True):
        fields(row, first=first)
        check(positive(row["v8"]) and positive(row["v9"]), "head latency")
    for key in ("v8", "v9"):
        us = median(s[key] for s in samples)
        fields(data[key], median_us=us, logical_weight_GB_s=data["original_bytes"] / us / 1e3)
    fields(data, median_gain_pct=median(100 * (1 - s["v9"] / s["v8"]) for s in samples),
           wins=sum(s["v9"] < s["v8"] for s in samples))


def validate(jobs):
    stock, totals, cells = {}, Counter(), defaultdict(list)
    # Collect stock references first, including separate first-token hashes.
    jobs = sorted(jobs, key=lambda job: job[1]["native"] != "stock")
    for path, report in jobs:
        try:
            n, k = report["new_tokens"], report["pairs"]
            if k == -2:
                profile(report, stock)
                totals["traces"] += len(report["cases"])
                continue
            tasks = EXTRA if k == 0 else TASKS
            for i, (task, case) in enumerate(zip(tasks, report["cases"], strict=True)):
                fields(case, task=task)
                m, prompt_hash = tasks[task]
                check(hashlib.sha256(case["prompt"].encode()).hexdigest() == prompt_hash,
                      f"{task} prompt differs")
                exact(case, report, m, stock)
                if k <= 0:
                    totals["stock_checks"] += 1
                    continue
                passed = timing(case, report, m, i)
                if report["native"] != "lean_dispatch":
                    totals["ablation_pairs"] += k
                elif n == 1:
                    totals["first_token_pairs"] += k
                else:
                    totals["primary_pairs"] += k
                    totals["primary_cells"] += 1
                    totals["passed_60"] += int(passed)
                    cells[task, n].append((case["timing"]["median_gain_pct"], passed))
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{path} failed: {exc}") from exc

    for task in TASKS:
        for n in (1, 24):
            check(stock[task, n][0][0] == stock[task, 48][0][0][:n], "stock prefix differs")
    return totals, cells


def summary(totals, cells):
    print(json.dumps(dict(totals), sort_keys=True))
    print("Paired median latency reduction across the two runs on each of two GPUs:")
    for (task, n), results in cells.items():
        check(len(results) == 4, "expected four runs per scenario")
        gains, passed = zip(*results)
        print(f"{task:4} {n}: {min(gains):.2f}% to {max(gains):.2f}% | pass {sum(passed)}/4")
    print("All primary cells meet 60%:", totals["passed_60"] == totals["primary_cells"])


def main():
    micro()
    source = source_sha256()
    jobs = list(reports(source))
    totals, cells = validate(jobs)
    print(f"Evidence OK: {len(jobs)} reports, 3 microbenchmarks, 40 offline HIP checks.")
    print(f"Source SHA-256: {source}")
    summary(totals, cells)


if __name__ == "__main__":
    main()
