"""Recompute the v10 evidence with Python 3.10+ standard library only.

Run from the repository with python results/packed/verify.py. This checks
stored outputs, call counts, traces, storage, timing pairs and tuning data.
No prompts or model weights are loaded from external sources.
"""

import ast
import json
import random
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from prefill import verify as base


INCREMENTAL = {f"inc{n}": ("packed", "full", n, 12) for n in (24, 48)}
MAIN = {label: ("packed", *spec[1:]) for label, spec in base.MAIN.items()}
MAIN.update(INCREMENTAL)
ABLATION = dict(
    mlp24=("packed", "compact", 24, 12), mlp48=("packed", "compact", 48, 12),
    profile=("packed", "full", 8, -2), **INCREMENTAL,
)
# Rows, columns, number of matrices sharing one int32 fallback flag per row.
SHAPES = {"gate": (18944, 3584, 2), "down": (3584, 18944, 1),
          "out": (3584, 3584, 1), "head": (152064, 3584, 1)}
# Observed flags for the frozen checkpoint, in zero-based layer order.
FALLBACK = {
    "gate": [16, 21, 12, 1, 5, 2, 3, 3, 4, 1, 1, 4, 1, 2, 2, 5, 4, 2, 4, 2, 4, 4, 3, 4, 2, 4, 1, 2],
    "down": [3, 10, 2, 2, 2, 0, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 1, 2, 1, 1, 1, 2, 2, 2, 1, 1, 1],
}


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def tiles(path):
    """Read literal tile definitions without importing PyTorch or Triton."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    values = [node.value for node in tree.body if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "TILES" for t in node.targets)]
    base.check(len(values) == 1, f"expected one TILES definition in {path.name}")
    return ast.literal_eval(values[0])


def packed_bytes(kind):
    rows, columns, matrices = SHAPES[kind]
    return 13 * (rows * columns // 8) * matrices + 4 * rows


def tune(source):
    """Check the three layer-12 trials, including the rejected O projection."""
    data = read("tune.json")
    base.fields(data, model=base.MODEL, layer=12, graph=False, seed=94210, source_sha256=source)
    base.fields(data["device"], name=base.GPU, arch="89", backend="cuda", runtime="12.8",
                wave_size=32, torch="2.8.0+cu128", triton="3.4.0")
    grid = tiles(ROOT / "tune.py")
    base.check(list(grid) == ["gate", "down", "out"], "tune operators")
    winners = {}
    for kind, result in zip(grid, data["results"], strict=True):
        bad = FALLBACK[kind][12] if kind in FALLBACK else 0
        base.fields(result, kind=kind, repeats=50, mismatches=0, fallback_rows=bad,
                    packed_bytes=packed_bytes(kind))
        keys = [str(tile) for tile in grid[kind]] + ["original"]
        order = keys.copy()
        rng = random.Random(325)
        rounds = result["timings_us"]
        base.check(len(rounds) == 10, f"missing {kind} rounds")
        for row in rounds:
            rng.shuffle(order)
            base.check(list(row) == order, f"{kind} tuning order")
            base.check(all(base.positive(v) for v in row.values()), f"{kind} invalid latency")
        times = {key: median(row[key] for row in rounds) for key in keys}
        base.fields(result, median_us=times)
        winner = min(times, key=times.get)
        if winner != "original":
            winners[kind] = ast.literal_eval(winner)
    base.check(winners == tiles(base.PACKAGE / "packed_bench.py")
               == {"gate": (1, 1, 16), "down": (2, 2, 16)}, "tuning and production tiles differ")
    return winners


def storage(choices):
    result = {
        name: dict(tile=list(tile), extra_bytes=28 * packed_bytes(name), fallback_rows=FALLBACK[name])
        for name, tile in choices.items()
    }
    result["head"] = dict(extra_bytes=packed_bytes("head"), fallback_rows=15)
    return result


def hip(fingerprints):
    digests = {f"amd_optimizer.{Path(name).stem}": value
               for name, value in fingerprints.items() if name.endswith(".py")}
    stages = {
        "pack_gate": (dict(N=18944, K=3584, S=32), {}),
        "pack_down": (dict(N=3584, K=18944, S=32), {}),
        "decode_gate": (dict(BM=1, U=2), dict(num_warps=1, num_stages=1, enable_fp_fusion=False)),
        "decode_down": (dict(K=18944, S=32, BM=2, U=2), dict(num_warps=2, num_stages=1)),
    }
    base.hip_trials(read("hipcheck.json"), "packed_mlp", digests, stages)


def sources():
    return dict(base=base.source_sha256(), **{
        name: base.file_hash(base.PACKAGE / name) for name in ("packed_mlp.py", "packed_bench.py")
    })


def repeats(jobs, folder, control):
    """Same device, sources, seeds, task order and outputs, new timing samples."""
    for path, original in jobs:
        if (not path.startswith(("main_", "replica_")) or original["native"] != control
                or original["pairs"] <= 0):
            continue
        name = f"{folder}/{path}"
        data = read(name)
        base.fields(data, **{k: v for k, v in original.items() if k not in {"setup_ms", "cases"}})
        base.check(base.positive(data["setup_ms"]), f"invalid setup for {name}")
        for c, ref in zip(data["cases"], original["cases"], strict=True):
            base.fields(c, task=ref["task"], prompt=ref["prompt"])
            base.check(c["samples"] != ref["samples"], f"copied samples in {name}: {ref['task']}")
        yield name, data


def verify_fresh(jobs):
    stock = [(path, d) for path, d in jobs if d["native"] == "stock"]
    comparisons = list(repeats(jobs, "fresh", "full"))
    clean = list(repeats(jobs, "clean", "lean_dispatch"))
    totals, cells = base.validate(stock + comparisons + clean)
    base.check(totals["ablation_pairs"] == 144 and totals["primary_pairs"] == 288
               and totals["first_token_pairs"] == 72, "missing fresh process repeats")
    print("Fresh processes, timings before any profiling (same stock checks reused):")
    base.summary(totals, cells)


def main():
    fingerprints = sources()
    hip(fingerprints)
    expected = storage(tune(fingerprints["packed_mlp.py"]))
    jobs = list(base.suite(read, 10, dict(sources=fingerprints), MAIN, ABLATION))
    for path, report in jobs:
        base.fields(report, storage=expected)
        base.check(base.positive(report["setup_ms"]), f"{path} invalid setup time")
    totals, cells = base.validate(jobs)
    print(f"Evidence OK: {len(jobs)} reports, 3 tuning trials, 16 offline HIP checks.")
    print("Source SHA-256:", json.dumps(fingerprints, sort_keys=True))
    print("Extra packed bytes including head:", sum(op["extra_bytes"] for op in expected.values()))
    base.summary(totals, cells)
    verify_fresh(jobs)


if __name__ == "__main__":
    main()
