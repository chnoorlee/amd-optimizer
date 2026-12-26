"""Recompute the auxiliary measurements with the standard library only."""
import hashlib
import itertools
import json
import random
from statistics import median

from verify import ROOT, base, check_restores, check_storage, reference, sources


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def micro(name):
    data = read(f"{name}.json")
    down = name == "down"
    seed = 203311 if down else 1203311
    base.fields(data, seed=seed, length=2033, graph=False, repeats=20 if down else 16)
    if down:
        base.fields(data, source_sha256=base.file_hash(base.PACKAGE / "long_down11.py"),
                    previous_sha256=base.file_hash(base.PACKAGE / "qwen_down9.py"),
                    script_sha256=base.file_hash(ROOT / "down.py"), scales=[0.125, 1., 8.],
                    mismatched_elements={"down9": [0]*3, "down11": [0]*3})
        keys = ("native", "down9", "down11")
        samples = [sample["us"] for sample in data["samples"]]
        orders = [sample["order"] for sample in data["samples"]]
        gains = data["median_gain_pct"]
    else:
        source = (base.PACKAGE / "long_gate11.py").read_text(encoding="utf-8")
        if name != "gate":
            source = source.replace("TILE = (128, 32, 4, 2, 16)", f"TILE = {tuple(data['tile'])}")
        base.check(f"TILE = {tuple(data['tile'])}" in source, "gate tile mismatch")
        base.fields(data, source_sha256=hashlib.sha256(source.encode()).hexdigest())
        for row, scale in zip(data["bitwise_checks"], (0.125, 1., 8.), strict=True):
            base.fields(row, scale=scale, mismatches={"previous": 0, "candidate": 0})
        keys = ("reference", "previous", "candidate")
        samples = data["pairs_us"]
        orders = [list(sample) for sample in samples]
        gains = data["paired_reduction_pct"]
    expected = list(itertools.permutations(keys)) * 4
    random.Random(seed).shuffle(expected)
    for row, order, actual in zip(samples, expected, orders, strict=True):
        base.check(list(order) == actual and set(row) == set(keys), "unexpected order")
        base.check(all(base.positive(value) for value in row.values()), "invalid event time")
    base.fields(data["median_us"], **{key: median(row[key] for row in samples) for key in keys})
    for key in keys[:-1]:
        gain = median(100 * (1 - row[keys[-1]] / row[key]) for row in samples)
        base.fields(gains, **{key: gain})
    print(name, {k: round(v, 3) for k, v in gains.items()})


def common(data, switching):
    base.fields(data, sources=sources(), model=base.MODEL, card="7", graph=False,
                compile=False, transformers="5.27.1")
    if switching:
        base.fields(data, runner=base.file_hash(ROOT / "ablate.py"), custom="fast")
        check_storage(dict(data, long_down=True, long_gate=True))
    else:
        base.fields(data, revision=11, native="packed", custom="single", complete=True,
                    long_down=True, long_gate=True, precision="bf16", cache="dynamic",
                    generation="GenerationMixin._sample", batch=1, greedy=True)
        check_storage(data)


def timing(case, meta, task, index, stock, switching):
    m, digest = base.TASKS[task]
    base.fields(case, task=task)
    base.check(hashlib.sha256(case["prompt"].encode()).hexdigest() == digest, "wrong prompt")
    schema = "all9" if m == 2033 and meta["long_down"] else "packed"
    report = dict(meta, native="packed", custom=schema)
    base.exact(case, report, m, stock)
    check_restores(case, meta)
    if switching:
        # chat._case names the positive stability verdict "accepted".
        case = dict(case, stable_positive=case["accepted"], meets_60=False)
    base.timing(case, report, m, index)
    stats = case["timing"]
    print(task, meta["new_tokens"], *[round(stats[f], 3) for f in (
        "native_ms", "custom_ms", "median_gain_pct", "ci_low_pct", "ci_high_pct"
    )])


def profile(path, stock, switching):
    data = read(path)
    common(data, switching)
    base.fields(data, new_tokens=8)
    expected = itertools.product(("zh", "logs"), (False, True))
    for (task, custom), row in zip(expected, data["cases"], strict=True):
        base.fields(row, task=task, custom=custom, valid=True)
        fused = custom and task == "logs"
        y = base.row_check(row["output"], "all9" if fused else "packed", base.TASKS[task][0], 8)
        base.check(y[0] == stock[task, 24][0][0][:8], "trace output differs")
        runtime, kernels = row["runtime"], row["kernels"]
        launches = sum(v for k, v in runtime.items() if "launchkernel" in k.lower())
        base.check(0 < launches <= sum(kernels.values()), "incomplete trace")
        base.check(not any("graph" in k.lower() for k in runtime), "graph in trace")
        sparse = switching or custom
        for key, count in dict(_gate11=28*fused, _down11=28*fused,
                               _prefill_gate=28*(not fused), _sparse_gate=196*sparse,
                               _sparse_down=196*sparse, _sparse_head=8*sparse,
                               _materialize=84*(custom and not switching)).items():
            base.check(kernels.get(key, 0) == count, f"unexpected {key} count in {path}")
    print(path, "traces OK")


def isolated(stock):
    for label, n, seed in (("restore", 1, 11400), ("fast24", 24, 11410), ("fast48", 48, 11420)):
        data = read(f"isolate/{label}.json")
        base.fields(data, sources=sources(), runner=base.file_hash(ROOT / "isolate.py"),
                    model=base.MODEL, transformers="5.27.1", card="5", graph=False, compile=False,
                    long_down=False, long_gate=True, pairs=12, seed=seed, new_tokens=n, label=label)
        check_storage(data)
        meta = dict(data, custom="single" if n == 1 else "fast")
        for i, (task, case) in enumerate(zip(base.TASKS, data["cases"], strict=True)):
            print(label, end=" ")
            timing(case, meta, task, i, stock, True)


def hip():
    data = read("hip.json")
    expected = {
        "amd_optimizer." + stem: base.file_hash(base.PACKAGE / f"{stem}.py")
        for stem in ("long_gate11", "long_down11", "single11")
    }
    base.fields(data, passed=32, total=32, sources_sha256=expected, hardware_timings=False,
                kernel_executed=False, mode="offline_hip_compile", triton_version="3.4.0")
    targets = {"gfx942": 64, "gfx950": 64, "gfx1100": 32, "gfx1201": 32}
    ops = set()
    for row in data["trials"]:
        base.fields(row, success=True, wave_size=targets[row["arch"]])
        ops.add((row["arch"], row["op"]))
    base.check(len(ops) == len(data["trials"]) == 32, "missing HIP target or operator")
    base.check(len({op for _, op in ops}) == 8, "inconsistent HIP cases")
    print("Offline HIP 32/32")


def main():
    hip()
    for name in ("gate_tuning_2stages", "gate_tuning_3stages", "gate", "down"):
        micro(name)
    stock = reference()
    switches = {
        "gate": [[False, False], [True, False]],
        "down": [[True, False], [True, True]],
        "both": [[False, False], [True, True]],
    }
    for i, n in enumerate((1, 24, 48)):
        labels = list(switches)
        for j, label in enumerate(labels[i:] + labels[:i]):
            data = read(f"switches/{label}{n}.json")
            common(data, True)
            base.fields(data, new_tokens=n, pairs=12, seed=11200 + i*10 + j, switches=switches[label])
            print(label, end=" ")
            meta = dict(data, long_down=data["switches"][1][1])
            timing(data["case"], meta, "logs", 0, stock, True)
    profile("switches/profile.json", stock, True)
    for n, seed in ((24, 11001), (48, 11020)):
        data = read(f"inc/main_inc{n}.json")
        common(data, False)
        base.fields(data, new_tokens=n, pairs=12, seed=seed)
        for i, (task, case) in enumerate(zip(base.TASKS, data["cases"], strict=True)):
            timing(case, data, task, i, stock, False)
    profile("inc/main_profile.json", stock, False)
    isolated(stock)
    print("Auxiliary evidence OK")


if __name__ == "__main__":
    main()
