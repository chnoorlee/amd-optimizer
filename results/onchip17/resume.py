"""Run or verify both suites in order, checking earlier runs before proceeding.

From the project root, with QWEN7 pointing to Qwen2.5-7B-Instruct:
python -S results/onchip17/resume.py --after-v16 runs/resume16_... 3 1
python -S results/onchip17/resume.py --after-v16 runs/resume16_... --verify runs/resume17_...
python -S results/onchip17/resume.py --after-v16 runs/resume16_... --wide --after-v17 runs/resume17_... 3 1
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reuse16 import resume as runner, verify as v16
from prefill.verify import check, fields, TASKS, EXTRA, PACKAGE, file_hash, row_check
from direct12.verify import read


SUITES = ("main", "replica")
FLAGS = {"native": "--memory", "direct": "--compare-direct", "reuse": "--compare-reuse"}
WIDE_FLAGS = {**FLAGS, "onchip": "--compare-onchip"}
GPU_TESTS = {
    "test_gemm17.TestOnChip17.test_gate_up",
    "test_gemm17.TestOnChip17.test_down_residual",
    "test_gemm17.TestOnChip17.test_validation",
    "test_attention17.TestAttention17.test_fused_rounding_and_exceptions",
    "test_attention17.TestAttention17.test_fallback_and_guards",
}
WIDE_TESTS = {
    "test_gemm18.TestOnChip18.test_gate_up",
    "test_gemm18.TestOnChip18.test_down_residual",
    "test_attention18.TestShortQKV18.test_exact_bias_partition_order_and_exceptions",
    "test_attention18.TestShortQKV18.test_validation_before_launch",
}


def check_tests(log, wide=False):
    required = WIDE_TESTS if wide else GPU_TESTS
    lines = log.read_text(encoding="utf-8").strip().splitlines()
    # A compiler warning may appear between a test name and its "ok".
    # unittest prints either module.class or module.class.method in parentheses.
    pattern = re.compile(r"^(test_\w+) \((test_\w+\.\w+)(?:\.\1)?\)")
    discovered = {f"{m[2]}.{m[1]}" for s in lines if (m := pattern.match(s))}
    counts = [int(m[1]) for s in lines if (m := re.match(r"Ran (\d+) tests in ", s))]
    check(lines and lines[-1] == "OK" and len(counts) == 1 and counts[0] >= len(required)
          and required <= discovered,
          f"required GPU tests must pass without skips: {log}")


def launch(out, suite, group, card, uid, wide=False):
    name = f"{suite}_{group}"
    env = dict(os.environ, CARD=str(card), CUDA_VISIBLE_DEVICES=uid, PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               TORCHINDUCTOR_COMPILE_THREADS="1")
    if group == "tests":
        pattern = "test_*18.py" if wide else "test_*17.py"
        cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", pattern, "-v"]
    else:
        cmd = [sys.executable, "-m", "amd_optimizer.bench17", "--model", env["QWEN7"],
               "--backend", "cuda", "--suite", suite, WIDE_FLAGS[group], "--out", out / group]
        if wide:
            cmd.append("--wide")
    time.sleep(2)
    samples = []
    for i in range(4):
        if i:
            time.sleep(1)
        current, row = runner.sample(card)
        check(current == uid, f"GPU identity changed before {name}")
        samples.append(row)
    print(f"Starting {name} on GPU {card}: {samples}", flush=True)
    log = out / f"{name}.log"
    with log.open("x") as stream:
        code = runner.run_gpu(cmd, env, stream)
    record = dict(card=card, visible=hashlib.sha256(uid.encode()).hexdigest(),
                  samples=samples, exit_code=code)
    (out / f"{name}.launch.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
    check(code == 0, f"{name} failed, see {log}")
    if group == "tests":
        check_tests(log, wide)


def devices(out, capacity, wide=False):
    ids = {}
    for suite in SUITES:
        check_tests(out / f"{suite}_tests.log", wide)
        for group in ("tests", *(WIDE_FLAGS if wide else FLAGS)):
            data = read(out / f"{suite}_{group}.launch.json")
            fields(data, exit_code=0)
            card, uid = data["card"], data["visible"]
            check(type(card) is int and card >= 0 and v16.base.digest(uid), "invalid card identity")
            check(ids.setdefault(suite, (str(card), uid)) == (str(card), uid), "GPU changed")
            check(len(data["samples"]) == 4, "missing load samples")
            for load, free, watts in data["samples"]:
                check(type(load) is int and type(free) is int and type(watts) in (float, int)
                      and 0 <= load <= 15 and 40000 <= free <= capacity and 0 < watts <= 130,
                      f"GPU not idle at launch: {suite} {group}")
    check(all(len(set(column)) == 2 for column in zip(*ids.values())), "two distinct GPUs required")
    return ids


def manifest(out, wide=False):
    custom = "wide" if wide else "onchip"
    seeds = {"direct": 18001, "reuse": 18101, "onchip": 18401} if wide else {"direct": 17001, "reuse": 17101}
    for name, job in v16.v11.jobs():
        job.pop("card")
        yield out / "native" / name, name.split("_")[0], job
    for suite in SUITES:
        yield out / "native" / f"{suite}_{custom}_memory.json", suite, None
        for group in (WIDE_FLAGS if wide else FLAGS):
            control = "lean_dispatch" if group == "native" else group
            yield out / group / f"{suite}_profile.json", suite, dict(
                native=control, pairs=-2, seed=0, new_tokens=8)
            if group != "native":
                start = seeds[group] + (200 if suite == "replica" else 0)
                for i, n in enumerate((1, 24, 48)):
                    yield out / group / f"{suite}_inc{n}.json", suite, dict(
                        native=control, pairs=12, seed=start + 10 * i, new_tokens=n)


def check_onchip(row, long, wide=False):
    """Check actual device events independently of bench17's launch counters."""
    runtime, counts, times = row["runtime"], row["kernels"], row["gpu_us"]
    launches = sum(v for k, v in runtime.items() if "launchkernel" in k.lower())
    check(0 < launches <= sum(counts.values()) and all(type(v) is int and v > 0 for v in runtime.values())
          and not any("graph" in k.lower() for k in runtime), "invalid runtime launches")
    check(counts.keys() == times.keys() and all(type(v) is int and v > 0 for v in counts.values())
          and all(math.isfinite(t) and t >= 0 for t in times.values()), "invalid GPU activities")
    steps = 28 * 7
    expected = dict(_lookup12=8, _norm=57, _rotate=28, _sparse_head=8, _head_merge=8,
                    _norm7=57 * 7, _gqa=steps, _pair_gate14=steps, _pair_down14=steps,
                    _attention_mv13=2 * steps, _mma_gate17=28, _mma_down17=28)
    if long:
        expected.update(_merge=steps, _attention_mm15=56)
    elif wide:
        del expected["_mma_down17"]
        expected.update(_fused_down18=28, _attention_mm15=28, _attention_o17=28)
    else:
        expected.update(_down9_merge=28, _attention_mm15=28, _attention_o17=28)
    check({k: n for k, n in counts.items() if k.startswith("_")} == expected,
          f"unexpected v{18 if wide else 17} kernels")


def profile(report, stock):
    outputs = {}
    expected = [(task, side) for task in ("zh", "logs") for side in ("native", "custom")]
    for (task, side), row in zip(expected, report["cases"], strict=True):
        fields(row, task=task, custom=side == "custom", valid=True)
        m, arm = TASKS[task][0], report[side]
        fields(row["output"], restores=0)
        schema = "tile" if arm in ("wide", "onchip", "reuse") else arm
        v16.v15.attention_calls(row["output"], schema, m, 8)
        output = row_check(row["output"], "all9" if schema in ("tile", "direct") else schema, m, 8)
        check(output[0] == stock[task, 24][0][0][:8] and outputs.setdefault(task, output) == output,
              "profile outputs differ")
        if arm in ("wide", "onchip"):
            check_onchip(row, m == 2033, arm == "wide")
        else:
            v16.trace(row, arm, m)


def previous_timings(prior, after_v17=None):
    seen = v16.previous_timings()
    paths = [v16.ROOT / "direct" / f"main_inc{n}.json" for n in (1, 24)]
    paths.extend(p for p, _, job in v16.manifest(prior / "native", prior / "direct",
                                                prior / "tile", SUITES, False, repeats=True)
                 if job["pairs"] > 0)
    if after_v17 is not None:
        paths.extend(p for p, _, job in manifest(after_v17) if job and job["pairs"] > 0)
    for path in paths:
        for case in read(path)["cases"]:
            v16.v11.check_fresh(case, seen)
    return seen


def verify(out, prior, after_v17=None):
    wide = after_v17 is not None
    baseline = read(v16.v15.ROOT / "native/main_stock1.json")
    ids = devices(out, baseline["device"]["memory_bytes"] / 2**20, wide)
    hashes = v16.sources()
    files = ["bench17.py", "plan17.py", "gemm17.py", "attention17.py"]
    if wide:
        files.extend(("gemm18.py", "attention18.py"))
    for name in files:
        hashes[name] = file_hash(PACKAGE / name)
    stock, seen = v16.v11.reference(), previous_timings(prior, after_v17)
    rows, memory = [], {}
    for path, suite, job in manifest(out, wide):
        data = read(path)
        card, uid = ids[suite]
        fields(data, revision=18 if wide else 17, custom="wide" if wide else "onchip", card=card, visible=uid,
               visibility_filters={"CUDA_VISIBLE_DEVICES": uid})
        if wide:
            fields(data, tiles=dict(long_gate=[128, 16, 8, 1], long_down=[128, 32, 8, 1],
                                    short_qkv=[64, 16, 4, 2], short_down=[64, 16, 4, 2]))
        # Both candidates use the storage and call-count schema of v15/v16.
        v16.v15.identity(dict(data, revision=15, custom="tile"), hashes, baseline)
        if job is None:
            ref = read(v16.v15.ROOT / "native" / f"{suite}_tile_memory.json")
            v16.v15.identity(ref, v16.v15.sources(), baseline)
            v16.v14.memory(ref, stock)
            resident, peak = v16.v14.memory(data, stock)
            delta, peaks = v16.memory_deltas(data, ref)
            memory[suite] = dict(resident_bytes=resident, peak_bytes=peak,
                                 resident_delta_vs_v15=delta, peak_deltas_vs_v15=peaks,
                                 within_v15=delta <= 0 and max(peaks) <= 0)
            continue
        fields(data, complete=True, **job)
        k = job["pairs"]
        if k == -2:
            profile(data, stock)
            continue
        control = data["native"]
        schema = dict(data, custom="reuse", native="tile" if control in ("reuse", "onchip") else control)
        for i, (task, case) in enumerate(zip(EXTRA if k == 0 else TASKS, data["cases"], strict=True)):
            v16.check_case(schema, case, task, i, stock, seen)
            if k > 0:
                rows.append(dict(suite=suite, report=path.name, control=control, task=task,
                                 new_tokens=job["new_tokens"], **case["timing"], meets_60=case["meets_60"]))
    return summary(rows, memory, wide)


def summary(rows, memory, wide=False):
    verdict = dict(memory_within_v15=all(memory[s]["within_v15"] for s in SUITES))
    controls = {"direct": "stable_vs_v12", "reuse": "stable_vs_v16", "lean_dispatch": "native_meets_60"}
    if wide:
        controls["onchip"] = "stable_vs_v17"
    for control, key in controls.items():
        group = [r for r in rows if r["control"] == control]
        check(len(group) == (30 if control == "lean_dispatch" else 18), f"incomplete {control} timing")
        verdict[key] = all(r["meets_60" if control == "lean_dispatch" else "stable"] for r in group)
        verdict[control + "_wins"] = sum(r["wins"] for r in group)
        verdict[control + "_pairs"] = sum(r["count"] for r in group)
    return dict(verdict=verdict, memory=memory, timings=rows)


def verify_saved(out, prior, after_v17=None):
    report = verify(out, prior, after_v17)
    if (out / "summary.json").exists():
        check(read(out / "summary.json") == report, "summary does not match recomputed results")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-v16", type=Path, required=True)
    parser.add_argument("--wide", action="store_true", help="launch or verify v18 after v17")
    parser.add_argument("--after-v17", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("cards", type=int, nargs="*")
    args = parser.parse_args()
    if args.wide != (args.after_v17 is not None):
        parser.error("--wide and --after-v17 must be used together")
    if args.verify:
        if args.cards:
            parser.error("--verify takes no GPU indices")
    elif len(args.cards) != 2 or min(args.cards) < 0 or len(set(args.cards)) != 2:
        parser.error("choose two distinct nonnegative GPU indices")
    elif not os.getenv("QWEN7") or not (Path(os.environ["QWEN7"]) / "config.json").is_file():
        parser.error("set QWEN7 to the model directory")
    subprocess.run([sys.executable, "-S", runner.ROOT / "resume.py", "--verify", args.after_v16], check=True)
    if args.wide:
        verify_saved(args.after_v17, args.after_v16)
    out = args.verify
    if not out:
        with ThreadPoolExecutor(max_workers=2) as pool:
            uids = list(pool.map(runner.probe, args.cards))
            check(len(set(uids)) == 2, "two distinct GPUs required")
            Path("runs").mkdir(exist_ok=True)
            out = Path(tempfile.mkdtemp(prefix="resume18_" if args.wide else "resume17_", dir="runs"))
            print(f"New run: {out}", flush=True)
            for group in ("tests", *(WIDE_FLAGS if args.wide else FLAGS)):
                pending = [pool.submit(launch, out, s, group, card, uid, args.wide)
                           for s, card, uid in zip(SUITES, args.cards, uids, strict=True)]
                for task in pending:
                    task.result()
    if args.verify:
        report = verify_saved(out, args.after_v16, args.after_v17)
    else:
        report = verify(out, args.after_v16, args.after_v17)
        with (out / "summary.json").open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps(report["verdict"], indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc)) from None
