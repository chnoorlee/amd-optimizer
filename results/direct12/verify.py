"""Recompute paired v12 timings, outputs and kernel evidence with Python 3.10+.

Run python -S results/direct12/verify.py --single results/direct12/single
--require-profile --details from the project root. No GPU or model is needed.
The stock raw-logit hashes are from untimed checks. Timed rows retain match
flags, not copies of all vocabulary scores.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from lean11 import verify as v11
from prefill import verify as base


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sources():
    names = ("plan12.py", "gemm12.py", "bench12.py", "qwen_down9.py", "staged11.py", "embed12.py")
    return {**v11.sources(), **{name: base.file_hash(base.PACKAGE / name) for name in names}}


def identity(report, hashes, prior):
    base.fields(report, revision=12, sources=hashes, model=base.MODEL, device=prior["device"],
                custom="direct", compile=False, graph=False, precision="bf16", batch=1,
                greedy=True, cache="dynamic", generation="GenerationMixin._sample",
                transformers="5.27.1", kernels="0.19.3", storage=prior["storage"])
    base.check(v11.check_storage(report) == (True, True), "missing direct prefill")
    rows, cols = 152064, 3584
    lookup = report["embedding"]
    side = lookup["side_rows"]
    base.check(type(side) is int and 0 <= side <= rows, "invalid embedding side_rows")
    size = 4 * rows + 13 * rows * cols // 8 + 2 * max(1, side * cols)
    base.fields(lookup, checked=rows, checked_bytes=rows * cols * 2, bytes=size)
    card, visible = report["card"], report["visible"]
    base.check(isinstance(card, str) and card.isdigit() and base.digest(visible)
               and visible != hashlib.sha256(b"").hexdigest(), "missing GPU identity")
    return card, visible


def schema(arm, m):
    """Names of earlier counter schemas matching each projection path."""
    if arm == "direct":
        # all9 expects Gate-Up and Down on all three supported prompt lengths.
        return "all9"
    if arm == "single":
        # The v11 comparison uses fused Down on long prompts only.
        return "all9" if m == 2033 else "packed"
    return arm


def restores(arm, m):
    if arm == "single" or (arm == "direct" and m not in (52, 64, 2033)):
        return 84
    return 0


def check_case(report, case, task, index, stock, seen):
    k = report["pairs"]
    m, digest = (base.EXTRA if k == 0 else base.TASKS)[task]
    base.fields(case, task=task)
    base.check(hashlib.sha256(case["prompt"].encode()).hexdigest() == digest,
               f"prompt mismatch for {task}")
    control, candidate = report["native"], report["custom"]
    expected = dict(report, native=schema(control, m), custom=schema(candidate, m))
    base.exact(case, expected, m, stock)
    a, b = ("reference", "replacement") if k > 0 else ("native", "custom")
    base.fields(case[a], restores=restores(control, m))
    base.fields(case[b], restores=restores(candidate, m))
    if k <= 0:
        return
    for sample in case["samples"]:
        for arm in ("native", "custom"):
            base.fields(sample[arm], restores=restores(report[arm], m))
    # Recompute both execution orders, all 5000 bootstrap resamples, the CI,
    # latency reductions, wins, and the strict target from the raw pairs.
    base.timing(case, expected, m, index)
    v11.check_fresh(case, seen)


def memory(report, stock):
    data = report["memory"]
    v11.check_snapshot(data["setup"])
    expected = [(task, n) for task in base.TASKS for n in (1, 24, 48)]
    for (task, n), trial in zip(expected, data["trials"], strict=True):
        base.fields(trial, task=task, new_tokens=n)
        before, after = trial["before"], trial["after"]
        v11.check_snapshot(before)
        v11.check_snapshot(after)
        for key in ("allocated", "reserved"):
            base.check(before["peak_" + key] == before[key] <= after["peak_" + key],
                       f"invalid peak_{key} after reset")
        m = base.TASKS[task][0]
        row = trial["row"]
        base.fields(row, restores=0)
        output = base.row_check(row, schema("direct", m), m, n)
        base.check(output == stock[task, n][0], "memory probe differs from stock")
    return data["setup"]["allocated"], max(t["after"]["peak_allocated"] for t in data["trials"])


def trace(row, arm, m):
    runtime, counts, times = row["runtime"], row["kernels"], row["gpu_us"]
    launches = sum(v for k, v in runtime.items() if "launchkernel" in k.lower())
    base.check(0 < launches <= sum(counts.values())
               and all(type(v) is int and v > 0 for v in runtime.values())
               and not any("graph" in k.lower() for k in runtime), "runtime launch evidence")
    base.check(counts.keys() == times.keys()
               and all(type(v) is int and v > 0 for v in counts.values())
               and all(math.isfinite(v) and v >= 0 for v in times.values()), "GPU activity")
    direct, single = arm == "direct", arm == "single"
    wanted = dict(_lookup12=8 * direct, _materialize=restores(arm, m), _direct_gate12=28 * direct,
                  _direct_down12=28 * direct, _down9_merge=28 * (direct and m != 2033),
                  _gate11=28 * (single and m == 2033), _down11=28 * (single and m == 2033),
                  _prefill_gate=28 * (single and m != 2033))
    for kernel, count in wanted.items():
        base.check(counts.get(kernel, 0) == count, f"unexpected {kernel} count for {arm}")


def profile(report, stock):
    outputs = {}
    expected = [(task, arm) for task in ("zh", "logs") for arm in ("native", "custom")]
    for (task, side), row in zip(expected, report["cases"], strict=True):
        base.fields(row, task=task, custom=side == "custom", valid=True)
        m, arm = base.TASKS[task][0], report[side]
        base.fields(row["output"], restores=restores(arm, m))
        output = base.row_check(row["output"], schema(arm, m), m, 8)
        base.check(output[0] == stock[task, 24][0][0][:8], "profile tokens differ from stock")
        base.check(outputs.setdefault(task, output) == output, "profile outputs differ")
        trace(row, arm, m)


def manifest(native, single, suites, with_memory):
    for name, job in v11.jobs():
        prefix = name.split("_")[0]
        if prefix in suites:
            # Permit a different choice of idle cards from the previous run.
            job.pop("card")
            yield native / name, ("native", prefix), job
    for prefix in suites:
        if with_memory:
            yield native / f"{prefix}_direct_memory.json", ("native", prefix), None
        path = native / f"{prefix}_profile.json"
        if path.exists():
            yield path, ("native", prefix), dict(native="lean_dispatch", new_tokens=8,
                                                 pairs=-2, seed=0)
    if single:
        # This optional comparison has its own device and is never counted
        # towards the native 60% target.
        for n in (1, 24, 48):
            yield single / f"main_inc{n}.json", ("single", "main"), dict(
                native="single", new_tokens=n, pairs=12)
        path = single / "main_profile.json"
        if path.exists():
            yield path, ("single", "main"), dict(native="single", new_tokens=8, pairs=-2, seed=0)


def previous_timings():
    """Reject reuse of any complete timed arm from either v11 release mode."""
    seen = set()
    for name, job in v11.jobs():
        if job["pairs"] > 0:
            for mode in ("single", "fast"):
                for case in read(v11.ROOT / mode / name)["cases"]:
                    v11.check_fresh(case, seen)
    return seen


def verify(native, single=None, *, suite=None, with_memory=True, require_profile=False):
    suites = (suite,) if suite else ("main", "replica")
    hashes, stock = sources(), v11.reference()
    prior = read(v11.ROOT / "single/main_stock1.json")
    totals, results = Counter(), defaultdict(list)
    devices, snapshots = {}, {}
    seen, seeds, traces = previous_timings(), set(), set()
    embedding = None
    for path, group, job in manifest(native, single, suites, with_memory):
        try:
            report = read(path)
            gpu = identity(report, hashes, prior)
            base.check(devices.setdefault(group, gpu) == gpu, "GPU changed within suite")
            if embedding is None:
                embedding = report["embedding"]
                totals["embedding_bytes"] = embedding["bytes"]
            base.fields(report, embedding=embedding)
            if job is None:
                snapshots[group[1]] = memory(report, stock)
                totals["memory_checks"] += len(report["memory"]["trials"])
                continue
            base.fields(report, **job, complete=True)
            k, n = job["pairs"], job["new_tokens"]
            if k == -2:
                profile(report, stock)
                traces.add(group[0])
                totals["traces"] += len(report["cases"])
                continue
            if k > 0:
                new = set(range(report["seed"], report["seed"] + len(base.TASKS)))
                base.check(not new.intersection(seeds), "reused case seeds")
                seeds.update(new)
            tasks = base.EXTRA if k == 0 else base.TASKS
            for i, (task, case) in enumerate(zip(tasks, report["cases"], strict=True)):
                check_case(report, case, task, i, stock, seen)
                if k <= 0:
                    totals["stock_checks"] += 1
                    continue
                results[group[0], task, n].append((path.stem, case["timing"]))
                if group[0] == "single":
                    label = "single"
                elif n == 1:
                    label = "first_token"
                else:
                    label = "primary"
                    totals["primary_cells"] += 1
                    totals["passed_60"] += int(case["meets_60"])
                totals[label + "_pairs"] += k
                totals[label + "_wins"] += case["timing"]["wins"]
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{path} failed: {exc}") from exc
    count = len(suites)
    base.check(len({devices["native", p][1] for p in suites}) == count,
               "expected distinct GPUs for main and replica")
    base.fields(totals, primary_cells=12 * count, primary_pairs=144 * count,
                first_token_pairs=36 * count, stock_checks=15 * count)
    if require_profile:
        base.check(("single" if single else "native") in traces, "missing profiler evidence")
    return totals, results, snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, nargs="?", default=ROOT / "native")
    parser.add_argument("--single", type=Path, help="Include the direct comparison with v11 single")
    parser.add_argument("--suite", choices=("main", "replica"), help="Check one native suite only")
    parser.add_argument("--no-memory", action="store_true", help="Skip isolated memory probes")
    parser.add_argument("--require-profile", action="store_true")
    parser.add_argument("--details", action="store_true", help="Print each run and its paired 95%% CI")
    args = parser.parse_args()
    totals, results, snapshots = verify(args.native, args.single, suite=args.suite,
                                        with_memory=not args.no_memory,
                                        require_profile=args.require_profile)
    print("Verified native suites:", args.suite or "main, replica")
    print(json.dumps(totals, sort_keys=True))
    for suite, (resident, peak) in snapshots.items():
        print(f"{suite}: allocated {resident/2**30:.3f} GiB, request peak {peak/2**30:.3f} GiB")
    for (control, task, n), rows in sorted(results.items()):
        gains = [stat["median_gain_pct"] for _, stat in rows]
        print(f"{control:6} {task:4} {n:2} tokens, paired median reduction "
              f"{min(gains):.2f}% to {max(gains):.2f}% ({len(gains)} runs)")
        if args.details:
            for name, stat in rows:
                print(f"  {name:15} {stat['native_ms']:.2f} -> {stat['custom_ms']:.2f} ms, "
                      f"{stat['median_gain_pct']:.2f}%, 95% CI "
                      f"[{stat['ci_low_pct']:.2f}, {stat['ci_high_pct']:.2f}]%, "
                      f"control/direct first {stat['native_first_gain_pct']:.2f}% / "
                      f"{stat['custom_first_gain_pct']:.2f}%")
    print(f"Native primary cells meeting 60%: {totals['passed_60']}/{totals['primary_cells']}")


if __name__ == "__main__":
    main()
