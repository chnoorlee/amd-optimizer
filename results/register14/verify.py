"""Recompute paired v14 timings, outputs and kernel evidence with Python 3.10+.

Run python -S results/register14/verify.py --direct results/register14/direct
--mma results/register14/mma --require-profile --details from the project root. No GPU or
model is needed. The stock raw-logit hashes are from untimed checks. Timed rows retain match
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
from mma13 import verify as v13
from prefill import verify as base


def sources():
    names = ("bench14.py", "plan14.py", "gemm14.py", "attention14.py", "decode14.py")
    return {**v13.sources(), **{name: base.file_hash(base.PACKAGE / name) for name in names}}


def identity(report, hashes, prior):
    base.fields(report, revision=14, sources=hashes, model=base.MODEL, device=prior["device"],
                custom="register", compile=False, graph=False, precision="bf16", batch=1,
                greedy=True, cache="dynamic", generation="GenerationMixin._sample",
                transformers="5.27.1", kernels="0.19.3", storage=prior["storage"],
                embedding=prior["embedding"], attention_storage=prior["attention_storage"])
    base.check(v11.check_storage(report) == (True, True), "missing fused prefill")
    v13.attention_storage(report["attention_storage"])
    card, visible = report["card"], report["visible"]
    base.check(isinstance(card, str) and card.isdigit() and base.digest(visible)
               and visible != hashlib.sha256(b"").hexdigest(), "missing GPU identity")
    return card, visible


def attention_calls(row, arm, m, n):
    """Distinguish v14 register GEMM from v13 restores and the stock/dense paths."""
    if arm == "register":
        supported = m in (52, 64, 2033)
        base.fields(row, attention_restores=0 if supported else 56,
                    attention_gemm_calls=56 if supported else 0, attention_mv_calls=56 * (n - 1))
    elif arm == "mma":
        v13.attention_calls(row, n)
        base.check("attention_gemm_calls" not in row, "unexpected v14 counter in v13 control")
    else:
        base.check(arm in ("direct", "stock", "lean_dispatch"), "invalid control")
        base.check(not {"attention_mv_calls", "attention_restores", "attention_gemm_calls"} & row.keys(),
                   "unexpected attention counter in dense control")


def check_case(report, case, task, index, stock, seen):
    base.fields(report, custom="register")
    control, k, n = report["native"], report["pairs"], report["new_tokens"]
    m = (base.EXTRA if k == 0 else base.TASKS)[task][0]
    left, right = ("reference", "replacement") if k > 0 else ("native", "custom")
    attention_calls(case[left], control, m, n)
    attention_calls(case[right], "register", m, n)
    if k > 0:
        for sample in case["samples"]:
            attention_calls(sample["native"], control, m, n)
            attention_calls(sample["custom"], "register", m, n)
    # v12 checks all MLP/call counters, stock output and logit hashes, and recomputes
    # paired CIs and the target using the same schema as both compressed controls.
    schema = "direct" if control == "mma" else control
    v12.check_case(dict(report, native=schema, custom="direct"), case, task, index, stock, seen)


def memory(report, stock):
    snapshots = v12.memory(report, stock)
    for trial in report["memory"]["trials"]:
        m = base.TASKS[trial["task"]][0]
        attention_calls(trial["row"], "register", m, trial["new_tokens"])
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
    # Check device events independently of plan counters. A trace from an older
    # candidate may only be accepted on its corresponding comparison arm.
    base.check(arm in ("register", "mma", "direct", "lean_dispatch"), "invalid trace arm")
    steps = 28 * 7
    wanted = {}
    if arm != "lean_dispatch":
        wanted.update(_lookup12=8, _norm=57, _rotate=28, _sparse_head=8, _head_merge=8,
                      _norm7=57 * 7, _gqa=steps)
        if m == 2033:
            wanted["_merge"] = steps
        else:
            wanted["_down9_merge"] = 28
    if arm == "direct":
        wanted.update(_direct_gate12=28, _direct_down12=28, _sparse_gate=steps,
                      _sparse_down=steps, _qkv=steps, _project=steps)
    elif arm == "mma":
        wanted.update(_stripe_gate13=steps, _stripe_down13=steps, _attention_mv13=2 * steps,
                      _materialize=56, _mma_gate13=28, _mma_down13=28)
    elif arm == "register":
        wanted.update(_pair_gate14=steps, _pair_down14=steps, _attention_mv13=2 * steps,
                      _attention_mm14=56, _mma_gate14=28, _mma_down14=28)
    for kernel, count in wanted.items():
        base.check(counts.get(kernel) == count, f"unexpected {kernel} count for {arm}")
    extra = {k for k in counts if k.startswith("_")} - wanted.keys()
    base.check(not extra, f"unexpected kernels for {arm}: {sorted(extra)}")


def profile(report, stock):
    outputs = {}
    expected = [(task, arm) for task in ("zh", "logs") for arm in ("native", "custom")]
    for (task, side), row in zip(expected, report["cases"], strict=True):
        base.fields(row, task=task, custom=side == "custom", valid=True)
        m, arm = base.TASKS[task][0], report[side]
        base.fields(row["output"], restores=0)
        attention_calls(row["output"], arm, m, 8)
        schema = "all9" if arm in ("register", "mma", "direct") else arm
        output = base.row_check(row["output"], schema, m, 8)
        base.check(output[0] == stock[task, 24][0][0][:8], "profile tokens differ from stock")
        base.check(outputs.setdefault(task, output) == output, "profile outputs differ")
        trace(row, arm, m)


def manifest(native, direct, mma, suites, with_memory):
    yield from v12.manifest(native, None, suites, False)
    if with_memory:
        for prefix in suites:
            yield native / f"{prefix}_register_memory.json", ("native", prefix), None
    # Each version comparison is a separate experiment. They deliberately
    # share case seeds, but never samples, and do not count toward 60%.
    for control, folder in (("direct", direct), ("mma", mma)):
        if folder is None:
            continue
        for n, seed in ((1, 12001), (24, 12011), (48, 12021)):
            yield folder / f"main_inc{n}.json", (control, "main"), dict(
                native=control, new_tokens=n, pairs=12, seed=seed)
        path = folder / "main_profile.json"
        if path.exists():
            yield path, (control, "main"), dict(native=control, new_tokens=8, pairs=-2, seed=0)


def previous_timings():
    """Reject reuse of any complete timed arm from v11, v12 or v13."""
    seen = v13.previous_timings()
    for path, _, job in v13.manifest(v13.ROOT / "native", v13.ROOT / "direct",
                                     ("main", "replica"), False):
        if job["pairs"] > 0:
            for case in v12.read(path)["cases"]:
                v11.check_fresh(case, seen)
    return seen


def verify(native, direct=None, mma=None, *, suite=None, with_memory=True, require_profile=False):
    suites = (suite,) if suite else ("main", "replica")
    hashes, stock = sources(), v11.reference()
    direct_ref = v12.read(v12.ROOT / "native/main_stock1.json")
    v12.identity(direct_ref, v12.sources(), v12.read(v11.ROOT / "single/main_stock1.json"))
    prior = v12.read(v13.ROOT / "native/main_stock1.json")
    v13.identity(prior, v13.sources(), direct_ref)
    totals, results = Counter(), defaultdict(list)
    devices, snapshots = {}, {}
    seen, seeds, traces = previous_timings(), set(), set()
    attention = prior["attention_storage"]
    totals["embedding_bytes"] = prior["embedding"]["bytes"]
    totals["attention_bytes"] = sum(item["bytes"] for item in attention)
    totals["attention_checked_bytes"] = sum(item["checked_bytes"] for item in attention)
    for path, group, job in manifest(native, direct, mma, suites, with_memory):
        try:
            report = v12.read(path)
            gpu = identity(report, hashes, prior)
            base.check(devices.setdefault(group, gpu) == gpu, "GPU changed within suite")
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
                new = {(group[0], report["seed"] + offset) for offset in range(len(base.TASKS))}
                base.check(not new.intersection(seeds), "reused case seeds")
                seeds.update(new)
            tasks = base.EXTRA if k == 0 else base.TASKS
            for i, (task, case) in enumerate(zip(tasks, report["cases"], strict=True)):
                check_case(report, case, task, i, stock, seen)
                if k <= 0:
                    totals["stock_checks"] += 1
                    continue
                results[group[0], task, n].append((path.stem, case["timing"]))
                if group[0] != "native":
                    label = group[0]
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
    comparisons = {name for name, path in (("direct", direct), ("mma", mma)) if path is not None}
    for name in comparisons:
        base.check(totals[name + "_pairs"] == 108, f"incomplete {name} comparison")
    if require_profile:
        missing = (comparisons or {"native"}) - traces
        base.check(not missing, f"missing profiler evidence for {sorted(missing)}")
    return totals, results, snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, nargs="?", default=ROOT / "native")
    parser.add_argument("--direct", type=Path, help="Include the comparison with v12 direct")
    parser.add_argument("--mma", type=Path, help="Include the comparison with v13 mma")
    parser.add_argument("--suite", choices=("main", "replica"), help="Check one native suite only")
    parser.add_argument("--no-memory", action="store_true", help="Skip isolated memory probes")
    parser.add_argument("--require-profile", action="store_true")
    parser.add_argument("--details", action="store_true", help="Print each run and its paired 95%% CI")
    args = parser.parse_args()
    totals, results, snapshots = verify(args.native, args.direct, args.mma, suite=args.suite,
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
                      f"control/register first {stat['native_first_gain_pct']:.2f}% / "
                      f"{stat['custom_first_gain_pct']:.2f}%")
    print(f"Native primary cells meeting 60%: {totals['passed_60']}/{totals['primary_cells']}")


if __name__ == "__main__":
    main()
