"""Recompute v11 end-to-end evidence from saved samples with Python 3.10+.

Run e.g. python -S results/lean11/verify.py results/lean11/single --packed results/lean11/packed11
The model, prompts, cards, job seeds and reference outputs are shared with v10.
Raw logits are checked by their recorded digests, outside the timing loop.
The isolated memory trials record IDs and decoded text but no raw logits.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from packed import verify as packed
from prefill import verify as base


def sources():
    files = ("long_gate11.py", "long_down11.py", "single11.py", "plan11.py", "bench11.py")
    return {**packed.sources(), **{name: base.file_hash(base.PACKAGE / name) for name in files}}


def jobs():
    """The two original suites without v10-only profiles and ablations."""
    manifest = packed.read("jobs.json")
    used = set()
    for prefix in ("main", "replica"):
        expected = {label: spec[1:] for label, spec in base.MAIN.items() if label != "profile"}
        for job in manifest[prefix].split():
            control, count, pairs, seed, label = job.split(",")
            if control not in ("lean_dispatch", "stock") or label == "profile":
                continue
            n, k, seed = int(count), int(pairs), int(seed)
            base.check(expected.pop(label) == (control, n, k), f"invalid job {job}")
            if k > 0:
                seeds = set(range(seed, seed + len(base.TASKS)))
                base.check(not used.intersection(seeds), "duplicate seed")
                used.update(seeds)
            else:
                base.check(seed == 0, "unexpected stock seed")
            yield f"{prefix}_{label}.json", dict(
                card=base.CARDS[prefix], native=control, new_tokens=n, pairs=k, seed=seed,
            )
        base.check(not expected, f"missing {prefix} jobs: {list(expected)}")


def counter_spec(report, m):
    """Select the existing counter schema for one input length.

    Both v11 modes have the packed counters, except when the long Down kernel
    is enabled. For that shape the v9 all9 schema requires 28 fused Down calls.
    Only the expected counter schema changes. No observed sample is rewritten.
    """
    base.check(type(report["long_down"]) is bool, "invalid long_down flag")
    base.check(report["custom"] in ("single", "fast"), "unknown v11 candidate")
    schema = "all9" if m == 2033 and report["long_down"] else "packed"
    return {**report, "custom": schema}


def check_storage(report):
    """Check projected shapes, paired tables and claimed BF16 coverage."""
    # (layers, matrices sharing the row map, rows, columns, rows per tile)
    layout = {
        "head": (1, 1, 152064, 3584, 8),
        "gate": (28, 2, 18944, 3584, 1),
        "down": (28, 1, 3584, 18944, 2),
    }
    storage = report["storage"]
    base.check(storage.keys() == layout.keys(), "unexpected projections")
    matrices = checked_bytes = 0
    for kind, (layers, count, rows, cols, tile) in layout.items():
        entries = storage[kind]
        base.check(isinstance(entries, list) and len(entries) == layers, f"bad {kind} layers")
        for entry in entries:
            side = entry["side_rows"]
            base.check(type(side) is int and 0 <= side <= rows and side % tile == 0,
                       f"bad {kind} side_rows")
            # One shared int32 index per row. Each projection stores 13 bytes
            # per eight values and at least one BF16 for a non-null pointer.
            size = 13 * rows * cols // 8 + 2 * max(1, side * cols)
            base.fields(entry, bytes=4 * rows + count * size)
            matrices += count
            checked_bytes += 2 * count * rows * cols
    base.fields(report, checked=matrices, checked_bytes=checked_bytes)
    for flag in ("long_gate", "long_down"):
        base.check(type(report[flag]) is bool, f"invalid {flag} flag")
    return report["long_gate"], report["long_down"]


def check_restores(case, report):
    """Every prefill restores all MLP projections in single-copy mode only."""
    count = 84 if report["custom"] == "single" else 0
    if report["pairs"] <= 0:
        base.fields(case["native"], restores=0)
        base.fields(case["custom"], restores=count)
    else:
        base.fields(case["reference"], restores=0)
        base.fields(case["replacement"], restores=count)
        for sample in case["samples"]:
            base.fields(sample["native"], restores=0)
            base.fields(sample["custom"], restores=count)


def reference():
    """Anchor both GPUs' answers to the unmodified model from the prior release."""
    stock = {}
    for label in ("stock1", "stock24", "stock48", "extra"):
        data = packed.read(f"main_{label}.json")
        base.fields(data, model=base.MODEL, native="stock", complete=True)
        tasks = base.EXTRA if label == "extra" else base.TASKS
        for task, case in zip(tasks, data["cases"], strict=True):
            base.fields(case, task=task)
            base.exact(case, data, tasks[task][0], stock)
    return stock


def check_fresh(case, seen):
    """Reject reuse of an entire arm's timing series, even if counters changed."""
    for arm in ("native", "custom"):
        times = tuple(sorted(s[arm]["total_ms"] for s in case["samples"]))
        base.check(times not in seen, f"copied {arm} timings for {case['task']}")
        seen.add(times)


def check_identity(report, prior, mode, fingerprints):
    base.fields(report, revision=11, sources=fingerprints, model=base.MODEL,
                device=prior["device"], visible=prior["visible"], custom=mode,
                card=prior["card"], compile=False, graph=False, precision="bf16", batch=1,
                greedy=True, cache="dynamic", generation="GenerationMixin._sample",
                transformers="5.27.1", kernels="0.19.3")


def check_snapshot(snapshot):
    keys = ("allocated", "reserved", "peak_allocated", "peak_reserved")
    base.check(all(type(snapshot[k]) is int and snapshot[k] > 0 for k in keys),
               "bad memory bytes")
    allocated, reserved, peak, peak_reserved = (snapshot[k] for k in keys)
    base.check(allocated <= reserved <= peak_reserved and allocated <= peak <= peak_reserved,
               "invalid memory snapshot")


def check_memory(report, stock):
    """Memory probes are separate requests. Validate all nine against stock."""
    mode = report["custom"]
    memory = report["memory"]
    check_snapshot(memory["setup"])
    expected = [(task, n) for task in base.TASKS for n in (1, 24, 48)]
    for (task, n), trial in zip(expected, memory["trials"], strict=True):
        base.fields(trial, task=task, new_tokens=n)
        before, after = trial["before"], trial["after"]
        check_snapshot(before)
        check_snapshot(after)
        for key in ("allocated", "reserved"):
            base.check(before["peak_" + key] == before[key] <= after["peak_" + key],
                       f"bad peak_{key} after reset")
        row = trial["row"]
        m = base.TASKS[task][0]
        variant = "packed"
        if mode != "packed":
            variant = counter_spec(report, m)["custom"]
            base.fields(row, restores=84 if mode == "single" else 0)
        output = base.row_check(row, variant, m, n)
        base.check(output == stock[task, n][0], f"memory {task}/{n} differs from stock")
    return len(expected)


def memory_reports(folder, mode, fingerprints, stock, storage=None, flags=None):
    checked = 0
    for prefix in ("main", "replica"):
        path = Path(folder) / f"{prefix}_{mode}_memory.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        try:
            check_identity(report, packed.read(f"{prefix}_stock1.json"), mode, fingerprints)
            if mode != "packed":
                base.check(check_storage(report) == flags, "memory probe kernel flags changed")
                base.fields(report, storage=storage)
            checked += check_memory(report, stock)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path} failed: {exc}") from exc
    return checked


def verify(folder):
    folder = Path(folder)
    mode = folder.name
    base.check(mode in ("single", "fast"), "expected a single or fast results folder")
    fingerprints = sources()
    stock = reference()
    totals, cells = Counter(), defaultdict(list)
    devices, flags, seen = {}, set(), set()
    storage = None
    for name, job in jobs():
        path = folder / name
        report = json.loads(path.read_text(encoding="utf-8"))
        try:
            prior = packed.read(name)
            check_identity(report, prior, mode, fingerprints)
            base.fields(report, **job, complete=True)
            base.fields(prior, **job, complete=True)
            visible = report["visible"]
            base.check(base.digest(visible) and devices.setdefault(job["card"], visible) == visible,
                       "inconsistent device")
            flags.add(check_storage(report))
            if storage is None:
                storage = report["storage"]
            base.fields(report, storage=storage)
            n, k = job["new_tokens"], job["pairs"]
            if k > 0:
                for old in (prior, packed.read("clean/" + name)):
                    for previous_case in old["cases"]:
                        check_fresh(previous_case, seen)
            tasks = base.EXTRA if k == 0 else base.TASKS
            for i, (task, case) in enumerate(zip(tasks, report["cases"], strict=True)):
                m, digest = tasks[task]
                base.fields(case, task=task)
                base.check(hashlib.sha256(case["prompt"].encode()).hexdigest() == digest,
                           f"prompt mismatch for {task}")
                spec = counter_spec(report, m)
                check_restores(case, report)
                base.exact(case, spec, m, stock)
                if k <= 0:
                    totals["stock_checks"] += 1
                    continue
                passed = base.timing(case, spec, m, i)
                check_fresh(case, seen)
                if n == 1:
                    totals["first_token_pairs"] += k
                else:
                    totals["primary_pairs"] += k
                    totals["primary_cells"] += 1
                    totals["passed_60"] += int(passed)
                    cells[task, n].append((case["timing"]["median_gain_pct"], passed))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path} failed: {exc}") from exc
    base.check(len(set(devices.values())) == 2, "expected two distinct GPUs")
    base.check(flags == {(True, mode == "single")}, f"unexpected {mode} long_gate or long_down")
    totals["memory_checks"] = memory_reports(folder, mode, fingerprints, stock, storage, flags.pop())
    totals["packed_bytes"] = sum(e["bytes"] for entries in storage.values() for e in entries)
    base.fields(totals, stock_checks=30, primary_cells=24, primary_pairs=288, first_token_pairs=72)
    base.check(len(cells) == 6 and all(len(v) == 4 for v in cells.values()),
               "missing primary comparison")
    return totals, cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--packed", type=Path, help="Check isolated v10 memory controls too")
    args = parser.parse_args()
    for folder in args.folders:
        totals, cells = verify(folder)
        print(f"Evidence OK: {folder}, 18 generation and 2 memory reports.")
        base.summary(totals, cells)
    if args.packed:
        checked = memory_reports(args.packed, "packed", sources(), reference())
        print(f"Packed v10 memory controls OK: {args.packed}, {checked} requests.")


if __name__ == "__main__":
    main()
