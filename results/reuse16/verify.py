"""Recompute paired v16 timings, outputs and kernel evidence with Python 3.10+.

Run python -S results/reuse16/verify.py --direct results/reuse16/direct
--tile results/reuse16/tile --repeats --require-profile --details from the project root. No GPU or
model is needed. The stock raw-logit hashes are from untimed checks. Timed rows retain match
flags, not copies of all vocabulary scores.
"""

import argparse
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
from register14 import verify as v14
from register15 import verify as v15


def sources():
    names = ("bench16.py", "plan16.py", "gemm16.py")
    return {**v15.sources(), **{name: base.file_hash(base.PACKAGE / name) for name in names}}


def identity(report, hashes, prior):
    # Storage, model checks and GPU evidence have exactly the v15 schema.
    base.fields(report, revision=16, custom="reuse")
    return v15.identity(dict(report, revision=15, custom="tile"), hashes, prior)


def check_case(report, case, task, index, stock, seen):
    # v16 changes only the physical MLP launches on long prefill. Logical
    # call counts, fallback, outputs and paired timing checks are unchanged.
    base.fields(report, custom="reuse")
    control = report["native"]
    base.check(control in ("tile", "direct", "stock", "lean_dispatch"), "invalid control")
    schema = "register" if control == "tile" else control
    v15.check_case(dict(report, native=schema, custom="tile"), case, task, index, stock, seen)


def trace(row, arm, m):
    if arm != "reuse":
        base.check(arm in ("tile", "direct", "lean_dispatch"), "invalid trace arm")
        return v15.trace(row, arm, m)
    if m != 2033:
        return v15.trace(row, "tile", m)
    runtime, counts, times = row["runtime"], row["kernels"], row["gpu_us"]
    launches = sum(v for k, v in runtime.items() if "launchkernel" in k.lower())
    base.check(0 < launches <= sum(counts.values())
               and all(type(v) is int and v > 0 for v in runtime.values())
               and not any("graph" in k.lower() for k in runtime), "runtime launch evidence")
    base.check(counts.keys() == times.keys()
               and all(type(v) is int and v > 0 for v in counts.values())
               and all(math.isfinite(v) and v >= 0 for v in times.values()), "GPU activity")
    # Validate actual device events including each unpack and each use.
    steps = 28 * 7
    wanted = dict(_lookup12=8, _norm=57, _rotate=28, _sparse_head=8, _head_merge=8,
                  _norm7=57 * 7, _gqa=steps, _merge=steps, _pair_gate14=steps,
                  _pair_down14=steps, _attention_mv13=2 * steps, _attention_mm15=56,
                  _stage16=336, _mma_gate16=224, _mma_down16=112)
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
        v15.attention_calls(row["output"], "tile" if arm == "reuse" else arm, m, 8)
        schema = "all9" if arm in ("reuse", "tile", "direct") else arm
        output = base.row_check(row["output"], schema, m, 8)
        base.check(output[0] == stock[task, 24][0][0][:8], "profile tokens differ from stock")
        base.check(outputs.setdefault(task, output) == output, "profile outputs differ")
        trace(row, arm, m)


def manifest(native, direct, tile, suites, with_memory, repeats=False):
    yield from v12.manifest(native, None, suites, False)
    if with_memory:
        for prefix in suites:
            yield native / f"{prefix}_reuse_memory.json", ("native", prefix), None
    # Both version comparisons have their own seeds and never count toward 60%.
    for control, folder, start in (("direct", direct, 16001), ("tile", tile, 16101)):
        if folder is None:
            continue
        for label in (("inc", "repeat") if repeats else ("inc",)):
            offset = start + (200 if label == "repeat" else 0)
            group = (control, label)
            for i, n in enumerate((1, 24, 48)):
                yield folder / f"main_{label}{n}.json", group, dict(
                    native=control, new_tokens=n, pairs=12, seed=offset + 10 * i)
            path = folder / ("main_repeatprofile.json" if label == "repeat" else "main_profile.json")
            if path.exists():
                yield path, group, dict(native=control, new_tokens=8, pairs=-2, seed=0)


def previous_timings():
    """Reject reuse of any complete timed arm from v11 through v15."""
    seen = v15.previous_timings()
    for path, _, job in v15.manifest(v15.ROOT / "native", v15.ROOT / "direct",
                                     v15.ROOT / "register", ("main", "replica"), False, repeats=True):
        if job["pairs"] > 0:
            for case in v12.read(path)["cases"]:
                v11.check_fresh(case, seen)
    return seen


def check_devices(devices, traces, comparisons, repeats, require_profile):
    base.check(not repeats or comparisons, "--repeats requires --direct or --tile")
    v15.check_devices(devices, traces, comparisons, repeats, require_profile)


def memory_deltas(current, previous):
    """Compare per-request allocations with the published single-model v15 runs."""
    data = current["memory"]
    old = previous["memory"]
    deltas = []
    for new, ref in zip(data["trials"], old["trials"], strict=True):
        base.fields(new, task=ref["task"], new_tokens=ref["new_tokens"])
        base.fields(new["row"], ids=ref["row"]["ids"], text=ref["row"]["text"])
        deltas.append(new["after"]["peak_allocated"] - ref["after"]["peak_allocated"])
    base.check(len(deltas) == 9, "missing memory trials")
    return data["setup"]["allocated"] - old["setup"]["allocated"], deltas


def verify(native, direct=None, tile=None, *, suite=None, with_memory=True, require_profile=False,
           repeats=False):
    suites = (suite,) if suite else ("main", "replica")
    hashes, stock = sources(), v11.reference()
    direct_ref = v12.read(v12.ROOT / "native/main_stock1.json")
    v12.identity(direct_ref, v12.sources(), v12.read(v11.ROOT / "single/main_stock1.json"))
    mma_ref = v12.read(v13.ROOT / "native/main_stock1.json")
    v13.identity(mma_ref, v13.sources(), direct_ref)
    register_ref = v12.read(v14.ROOT / "native/main_stock1.json")
    v14.identity(register_ref, v14.sources(), mma_ref)
    prior = v12.read(v15.ROOT / "native/main_stock1.json")
    v15.identity(prior, v15.sources(), register_ref)
    totals, results = Counter(), defaultdict(list)
    devices, snapshots = {}, {}
    seen, seeds, traces = previous_timings(), set(), set()
    attention = prior["attention_storage"]
    totals["embedding_bytes"] = prior["embedding"]["bytes"]
    totals["attention_bytes"] = sum(item["bytes"] for item in attention)
    totals["attention_checked_bytes"] = sum(item["checked_bytes"] for item in attention)
    for path, group, job in manifest(native, direct, tile, suites, with_memory, repeats):
        try:
            report = v12.read(path)
            gpu = identity(report, hashes, prior)
            base.check(devices.setdefault(group, gpu) == gpu, "GPU changed within suite")
            if job is None:
                snapshots[group[1]] = v14.memory(report, stock)
                ref = v12.read(v15.ROOT / "native" / f"{group[1]}_tile_memory.json")
                v15.identity(ref, v15.sources(), register_ref)
                v14.memory(ref, stock)
                resident, deltas = memory_deltas(report, ref)
                totals["resident_above_v15"] += int(resident > 0)
                totals["request_peaks_above_v15"] += sum(d > 0 for d in deltas)
                totals["memory_checks"] += len(report["memory"]["trials"])
                continue
            base.fields(report, **job, complete=True)
            k, n = job["pairs"], job["new_tokens"]
            if k == -2:
                profile(report, stock)
                traces.add(group)
                totals["traces"] += len(report["cases"])
                continue
            if k > 0:
                new = {report["seed"] + offset for offset in range(len(base.TASKS))}
                base.check(not new.intersection(seeds), "reused case seeds")
                seeds.update(new)
            tasks = base.EXTRA if k == 0 else base.TASKS
            for i, (task, case) in enumerate(zip(tasks, report["cases"], strict=True)):
                check_case(report, case, task, i, stock, seen)
                if k <= 0:
                    totals["stock_checks"] += 1
                    continue
                results[group[0], task, n].append((path.stem, case["timing"]))
                if group[0] == "native":
                    totals["all_native_cells"] += 1
                    totals["all_native_passed_60"] += int(case["meets_60"])
                if group[0] != "native":
                    label = group[0]
                elif n == 1:
                    label = "first_token"
                else:
                    label = "primary"
                    totals["primary_cells"] += 1
                    totals["passed_60"] += int(case["meets_60"])
                totals[label + "_stable"] += int(case["stable_positive"])
                totals[label + "_pairs"] += k
                totals[label + "_wins"] += case["timing"]["wins"]
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{path} failed: {exc}") from exc
    count = len(suites)
    base.check(all(len({devices["native", p][i] for p in suites}) == count for i in (0, 1)),
               "expected distinct GPUs for main and replica")
    base.fields(totals, primary_cells=12 * count, primary_pairs=144 * count,
                first_token_pairs=36 * count, stock_checks=15 * count)
    comparisons = {name for name, path in (("direct", direct), ("tile", tile)) if path is not None}
    for name in comparisons:
        base.check(totals[name + "_pairs"] == (216 if repeats else 108), f"incomplete {name} comparison")
    check_devices(devices, traces, comparisons, repeats, require_profile)
    return totals, results, snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, nargs="?", default=ROOT / "native")
    parser.add_argument("--direct", type=Path, help="Include the comparison with v12 direct")
    parser.add_argument("--tile", type=Path, help="Include the comparison with v15 tile")
    parser.add_argument("--suite", choices=("main", "replica"), help="Check one native suite only")
    parser.add_argument("--no-memory", action="store_true", help="Skip isolated memory probes")
    parser.add_argument("--repeats", action="store_true", help="Require second GPU for each version comparison")
    parser.add_argument("--require-profile", action="store_true")
    parser.add_argument("--details", action="store_true", help="Print each run and its paired 95%% CI")
    args = parser.parse_args()
    totals, results, snapshots = verify(args.native, args.direct, args.tile, suite=args.suite,
                                        with_memory=not args.no_memory,
                                        require_profile=args.require_profile, repeats=args.repeats)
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
                      f"control/reuse first {stat['native_first_gain_pct']:.2f}% / "
                      f"{stat['custom_first_gain_pct']:.2f}%")
    print(f"Native cells meeting 60% including first token: "
          f"{totals['all_native_passed_60']}/{totals['all_native_cells']}")
    print(f"Native primary cells meeting 60%: {totals['passed_60']}/{totals['primary_cells']}")


if __name__ == "__main__":
    main()
