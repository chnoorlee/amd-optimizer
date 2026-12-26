"""Recompute paired v13 timings, outputs and kernel evidence with Python 3.10+.

Run python -S results/mma13/verify.py --direct results/mma13/direct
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
from direct12 import verify as v12
from lean11 import verify as v11
from prefill import verify as base


def sources():
    names = ("bench13.py", "plan13.py", "gemm13.py", "attention13.py", "layout13.py")
    return {**v12.sources(), **{name: base.file_hash(base.PACKAGE / name) for name in names}}


def attention_storage(entries):
    """Recompute all QKV and output-projection sizes, excluding unchanged biases."""
    cols = 3584
    layout = [("qkv", 4608, 3), ("o", 3584, 1)] * 28
    base.check(isinstance(entries, list) and len(entries) == len(layout),
               "expected two attention entries per layer")
    for item, (kind, rows, matrices) in zip(entries, layout, strict=True):
        side = item["side_rows"]
        base.check(type(side) is int and 0 <= side <= rows and side % 2 == 0,
                   f"bad {kind} side_rows")
        size = 4 * rows + 13 * rows * cols // 8 + 2 * max(1, side * cols)
        base.fields(item, kind=kind, bytes=size, checked=matrices, checked_bytes=2 * rows * cols)


def identity(report, hashes, prior):
    base.fields(report, revision=13, sources=hashes, model=base.MODEL, device=prior["device"],
                custom="mma", compile=False, graph=False, precision="bf16", batch=1,
                greedy=True, cache="dynamic", generation="GenerationMixin._sample",
                transformers="5.27.1", kernels="0.19.3", storage=prior["storage"],
                embedding=prior["embedding"])
    base.check(v11.check_storage(report) == (True, True), "missing fused prefill")
    attention_storage(report["attention_storage"])
    card, visible = report["card"], report["visible"]
    base.check(isinstance(card, str) and card.isdigit() and base.digest(visible)
               and visible != hashlib.sha256(b"").hexdigest(), "missing GPU identity")
    return card, visible


def attention_calls(row, n):
    base.fields(row, attention_restores=56, attention_mv_calls=56 * (n - 1))


def check_case(report, case, task, index, stock, seen):
    # The v13 MLP, output and timing schema matches v12, including fallback restores.
    # Check the new attention counters separately on every measured request.
    base.fields(report, custom="mma")
    v12.check_case(dict(report, custom="direct"), case, task, index, stock, seen)
    if report["pairs"] > 0:
        attention_calls(case["replacement"], report["new_tokens"])
        for sample in case["samples"]:
            attention_calls(sample["custom"], report["new_tokens"])
    else:
        attention_calls(case["custom"], report["new_tokens"])


def memory(report, stock):
    snapshots = v12.memory(report, stock)
    for trial in report["memory"]["trials"]:
        attention_calls(trial["row"], trial["new_tokens"])
    return snapshots


def trace(row, arm, m):
    runtime, counts, times = row["runtime"], row["kernels"], row["gpu_us"]
    launches = sum(v for k, v in runtime.items() if "launchkernel" in k.lower())
    base.check(0 < launches <= sum(counts.values())
               and all(type(v) is int and v > 0 for v in runtime.values())
               and not any("graph" in k.lower() for k in runtime), "runtime launch evidence")
    base.check(counts.keys() == times.keys()
               and all(type(v) is int and v > 0 for v in counts.values())
               and all(math.isfinite(v) and v >= 0 for v in times.values()), "GPU activity")
    mma, direct = arm == "mma", arm == "direct"
    packed = mma or direct
    steps = 28 * 7
    wanted = dict(_lookup12=8 * packed, _materialize=56 * mma, _restore13=0,
                  _attention_mv13=2 * steps * mma, _qkv=steps * direct, _project=steps * direct,
                  _mma_gate13=28 * mma, _mma_down13=28 * mma,
                  _stripe_gate13=steps * mma, _stripe_down13=steps * mma,
                  _direct_gate12=28 * direct, _direct_down12=28 * direct,
                  _sparse_gate=steps * direct, _sparse_down=steps * direct,
                  _down9_merge=28 * (packed and m != 2033),
                  _sparse_head=8 * packed, _head_merge=8 * packed, _gqa=steps * packed,
                  _gate11=0, _down11=0, _prefill_gate=0)
    for kernel, count in wanted.items():
        base.check(counts.get(kernel, 0) == count, f"unexpected {kernel} count for {arm}")


def profile(report, stock):
    outputs = {}
    expected = [(task, arm) for task in ("zh", "logs") for arm in ("native", "custom")]
    for (task, side), row in zip(expected, report["cases"], strict=True):
        base.fields(row, task=task, custom=side == "custom", valid=True)
        m, arm = base.TASKS[task][0], report[side]
        base.fields(row["output"], restores=0)
        if arm == "mma":
            attention_calls(row["output"], 8)
        schema = "all9" if arm in ("mma", "direct") else arm
        output = base.row_check(row["output"], schema, m, 8)
        base.check(output[0] == stock[task, 24][0][0][:8], "profile tokens differ from stock")
        base.check(outputs.setdefault(task, output) == output, "profile outputs differ")
        trace(row, arm, m)


def manifest(native, direct, suites, with_memory):
    yield from v12.manifest(native, None, suites, False)
    if with_memory:
        for prefix in suites:
            yield native / f"{prefix}_mma_memory.json", ("native", prefix), None
    if direct:
        # The comparison with v12 has its own GPU and never counts toward 60%.
        for n, seed in ((1, 12001), (24, 12011), (48, 12021)):
            yield direct / f"main_inc{n}.json", ("direct", "main"), dict(
                native="direct", new_tokens=n, pairs=12, seed=seed)
        path = direct / "main_profile.json"
        if path.exists():
            yield path, ("direct", "main"), dict(native="direct", new_tokens=8, pairs=-2, seed=0)


def previous_timings():
    """Reject reuse of any complete timed arm from v11 or v12."""
    seen = v12.previous_timings()
    for path, _, job in v12.manifest(v12.ROOT / "native", v12.ROOT / "single",
                                     ("main", "replica"), False):
        if job["pairs"] > 0:
            for case in v12.read(path)["cases"]:
                v11.check_fresh(case, seen)
    return seen


def verify(native, direct=None, *, suite=None, with_memory=True, require_profile=False):
    suites = (suite,) if suite else ("main", "replica")
    hashes, stock = sources(), v11.reference()
    prior = v12.read(v12.ROOT / "native/main_stock1.json")
    v12.identity(prior, v12.sources(), v12.read(v11.ROOT / "single/main_stock1.json"))
    totals, results = Counter(), defaultdict(list)
    devices, snapshots = {}, {}
    seen, seeds, traces = previous_timings(), set(), set()
    attention = None
    for path, group, job in manifest(native, direct, suites, with_memory):
        try:
            report = v12.read(path)
            gpu = identity(report, hashes, prior)
            base.check(devices.setdefault(group, gpu) == gpu, "GPU changed within suite")
            if attention is None:
                attention = report["attention_storage"]
                totals["embedding_bytes"] = report["embedding"]["bytes"]
                totals["attention_bytes"] = sum(item["bytes"] for item in attention)
                totals["attention_checked_bytes"] = sum(item["checked_bytes"] for item in attention)
            base.fields(report, attention_storage=attention)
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
                if group[0] == "direct":
                    label = "direct"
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
        base.check(("direct" if direct else "native") in traces, "missing profiler evidence")
    return totals, results, snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, nargs="?", default=ROOT / "native")
    parser.add_argument("--direct", type=Path, help="Include the comparison with v12 direct")
    parser.add_argument("--suite", choices=("main", "replica"), help="Check one native suite only")
    parser.add_argument("--no-memory", action="store_true", help="Skip isolated memory probes")
    parser.add_argument("--require-profile", action="store_true")
    parser.add_argument("--details", action="store_true", help="Print each run and its paired 95%% CI")
    args = parser.parse_args()
    totals, results, snapshots = verify(args.native, args.direct, suite=args.suite,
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
                      f"control/mma first {stat['native_first_gain_pct']:.2f}% / "
                      f"{stat['custom_first_gain_pct']:.2f}%")
    print(f"Native primary cells meeting 60%: {totals['passed_60']}/{totals['primary_cells']}")


if __name__ == "__main__":
    main()
