"""Audit the interrupted v16 archive. This cannot certify the full benchmark."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reuse16 import check_extra, verify as v

# Explicit inventory. A missing completed report must fail, even in this audit.
FILES = {
    "native/main_reuse_memory.json", "native/replica_reuse_memory.json",
    "native/main_stock1.json", "native/replica_stock1.json",
    "native/replica_stock24.json", "native/replica_stock48.json",
    "native/main_extra.json", "direct/main_inc1.json", "direct/main_inc24.json",
}


def integrity():
    files = FILES | {"load.json", "tests.txt", "hip16.json", "resources16.json"}
    files.update(f"exploration/{op}{m}.txt" for op in ("gate", "down") for m in (64, 2033))
    lines = (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    expected = {f"{v.base.file_hash(ROOT / path)}  {path}" for path in files}
    v.base.check(sorted(lines) == sorted(expected), "archive digest mismatch")

    cuda = check_extra.read("resources16.json")
    sources = check_extra.read("hip16.json")["sources_sha256"]
    sources["results.reuse16.cuda_resources"] = v.base.file_hash(ROOT / "cuda_resources.py")
    v.base.fields(cuda, mode="offline_cuda_compile", arch="sm_89", alignment=16, triton="3.4.0",
                  ptxas="12.8", kernel_executed=False, hardware_timings=False, sources_sha256=sources)
    records = {(r["revision"], r["op"]): r for r in cuda["trials"]}
    v.base.check(len(records) == len(cuda["trials"]) == 16, "SM89 record count")
    for op in ("mma_gate_2033", "mma_down_2033"):
        row = records[16, op]
        counts = row["ptx_counts"]
        v.base.check(min(counts[k] for k in ("mma.sync.", "ldmatrix.sync.", "cp.async.cg.",
                                             "cp.async.wait_group")) > 0, "missing PTX operations")
        print(op, "offline SM89 spill stores/loads (bytes):",
              row["spill_stores_bytes"], row["spill_loads_bytes"])
    print(f"Checked {len(files)} file digests including pilot logs and offline compiler records.")


def launches():
    data = check_extra.read("load.json")
    v.base.fields(data, fields=["utilization_pct", "free_MiB", "power_W"], interval_seconds=1,
                  limits=dict(max_utilization_pct=15, min_free_MiB=40000, max_power_W=130))
    jobs = {r["job"]: r for r in data["launches"]}
    names = {"main", "replica", "direct", "tile", "micro"}
    pilots = {"gate2033", "down2033", "gate64", "down64"}
    v.base.check(set(jobs) == names | pilots and len(data["launches"]) == len(jobs), "job list")
    for name, row in jobs.items():
        v.base.fields(row, exit_code=int(name in names))
        if name in names:
            v.base.check("CUDA" in row["error"], "missing failure record")
        v.base.check(len(row["samples"]) == 4, "sample count")
        for util, free, watts in row["samples"]:
            v.base.check(0 <= util <= 15 and free >= 40000 and 0 < watts <= 130, "launch load")
    return jobs


def audit():
    print("PARTIAL v16 archive only. No native timing or full-suite verdict.")
    integrity()
    log = launches()
    stock, seen, hashes = v.v11.reference(), v.previous_timings(), v.sources()
    register = v.v12.read(v.v14.ROOT / "native/main_stock1.json")
    prior = v.v12.read(v.v15.ROOT / "native/main_stock1.json")
    v.v15.identity(prior, v.v15.sources(), register)
    actual = {p.relative_to(ROOT).as_posix() for d in ("native", "direct", "tile")
              for p in (ROOT / d).glob("*.json")}
    v.base.check(actual == FILES, f"unexpected inventory change: {actual ^ FILES}")
    checked, devices = set(), {}
    completed = extra = pairs = trials = 0
    for path, group, job in v.manifest(ROOT / "native", ROOT / "direct", None,
                                       ("main", "replica"), True):
        name = path.relative_to(ROOT).as_posix()
        if name not in FILES:
            continue
        checked.add(name)
        report = v.v12.read(path)
        gpu = v.identity(report, hashes, prior)
        key = group[1] if group[0] == "native" else group[0]
        v.base.fields(log[key], card=int(gpu[0]), visible=gpu[1])
        v.base.check(devices.setdefault(key, gpu) == gpu, "GPU changed")
        if job is None:
            resident, peak = v.v14.memory(report, stock)
            ref = v.v12.read(v.v15.ROOT / "native" / f"{key}_tile_memory.json")
            old_gpu = v.v15.identity(ref, v.v15.sources(), register)
            v.base.check(old_gpu == gpu, "different v15 memory device")
            v.v14.memory(ref, stock)
            delta, peaks = v.memory_deltas(report, ref)
            v.base.check(delta == 0 and max(peaks) < 0, "unexpected v15 memory comparison")
            trials += len(peaks)
            print(f"{key}: {resident} resident bytes, peak {peak}, peak deltas vs v15 {peaks}")
            continue
        partial = name == "native/main_extra.json"
        v.base.fields(report, **job, complete=not partial)
        tasks = list(v.base.EXTRA)[:4] if partial else v.base.TASKS
        for i, (task, case) in enumerate(zip(tasks, report["cases"], strict=True)):
            v.check_case(report, case, task, i, stock, seen)
            if partial:
                extra += 1
            elif job["pairs"] < 0:
                completed += 1
            else:
                pairs += job["pairs"]
                t = case["timing"]
                print(f'v12 vs v16 {task:4} {job["new_tokens"]:2} tokens: '
                      f'{t["native_ms"]:.2f} -> {t["custom_ms"]:.2f} ms, '
                      f'{t["median_gain_pct"]:+.2f}% [{t["ci_low_pct"]:.3f}, '
                      f'{t["ci_high_pct"]:.3f}], wins {t["wins"]}/12')
    v.base.check(checked == FILES and (completed, extra, pairs, trials) == (12, 4, 72, 18),
                 "partial inventory mismatch")
    v.base.check(all(len({gpu[i] for gpu in devices.values()}) == 3 for i in (0, 1)),
                 "expected three distinct GPUs")
    check_extra.hip(check_extra.configurations())
    print(f"{completed} stock checks plus {extra}/6 extra checks in an incomplete file, "
          f"{trials} memory trials, {pairs} v12 pairs. Missing 48-token timing and repeats.")


if __name__ == "__main__":
    audit()
