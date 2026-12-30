"""Recheck the two-token CPU timing pairs against the published 7B references."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from .check_evidence import check_aligned, read_group
from .turn_report import FIELDS, check, tokens, verify


ROOT = Path(__file__).with_name("evidence")


def positive(n):
    return type(n) is int and n > 0


def paired(observations, field, index=None):
    def get(row):
        return row[field] if index is None else row[field][index]

    full = [get(pair["full"]) for pair in observations]
    aligned = [get(pair["aligned"]) for pair in observations]
    reductions = [100 * (1 - b / a) for a, b in zip(full, aligned)]
    # Each pair is inserted in verified execution order. Keep both starts visible.
    by_start = {}
    for arm in ("full", "aligned"):
        group = [r for pair, r in zip(observations, reductions) if next(iter(pair)) == arm]
        by_start[arm] = dict(pairs=len(group), faster=sum(r > 0 for r in group),
                             median_reduction_pct=median(group))
    return dict(full_ms=median(full) / 1e6, aligned_ms=median(aligned) / 1e6,
                faster=sum(b < a for a, b in zip(full, aligned)),
                median_reduction_pct=median(reductions), min_reduction_pct=min(reductions),
                max_reduction_pct=max(reductions), by_start=by_start)


def summarize(header, rows, native, aligned, sources):
    meta = native["meta"]
    setup = header["setup"]
    check(header["native_sha256"] == aligned["raw_sha256"] == sources["native"]
          and header["aligned_sha256"] == sources["aligned"], "source mismatch")
    check(header["device"] == meta["device"] == "cpu"
          and header["dtype"] == meta["dtype"] == "bfloat16"
          and type(header["threads"]) is int and header["threads"] == meta["threads"] == 1
          and type(header["repeats"]) is int and header["repeats"] == 6
          and header["versions"] == {k: meta[k] for k in ("python", "torch", "transformers")}
          and meta["model"] == "Qwen2.5-7B-Instruct" and meta["limit"] == 2
          and meta["hits_only"] is True, "timing profile")
    check(check_aligned(native, aligned)["aligned"] == 2 and setup["hashes"] == aligned["hashes"]
          and setup["sizes"] == aligned["sizes"] and positive(setup["seed_ns"])
          and positive(setup["pack_ns"]), "prefix setup")
    cases = {case["name"]: case for case in native["cases"]}
    check(list(cases) == ["single", "multi"] and len(rows) == 28, "incomplete timing set")
    unit = 4 * meta["layers"] * meta["heads"] * meta["head_dim"]
    results = {}
    stream = iter(rows)
    observations = {name: [] for name in cases}
    for i in range(-1, 6):
        for j, (name, case) in enumerate(cases.items()):
            pair = {}
            order = ("aligned", "full") if (i + j) % 2 else ("full", "aligned")
            for arm in order:
                row = next(stream)
                check(type(row["round"]) is int and (row["round"], row["case"], row["arm"])
                      == (i, name, arm), "pair order")
                controls = [trial["full"] for trial in case["trials"]]
                controls.append(aligned["cases"][name]["aligned"])
                check(row["exact"] is True and tokens(row["ids"], meta) and len(row["ids"]) == 2
                      and all(row[k] == ref[k] for ref in controls for k in FIELDS),
                      "output drift")
                times = row["emitted_ns"]
                check(len(times) == 2 and positive(row["thread_ns"]) and all(map(positive, times))
                      and positive(row["cache_init_ns"])
                      and row["cache_init_ns"] < times[0] < times[1], "invalid clock")
                sizes = row["logical_kv_bytes"]
                check(all(map(positive, sizes))
                      and sizes == [unit * (len(case["prompt"]) + k) for k in range(2)],
                      "logical KV")
                pair[arm] = row
            if i >= 0:
                observations[name].append(pair)
    for name, pairs in observations.items():
        results[name] = dict(pairs=len(pairs), first=paired(pairs, "emitted_ns", 0),
                             second=paired(pairs, "emitted_ns", 1),
                             restore_ms=median(p["aligned"]["cache_init_ns"] for p in pairs) / 1e6,
                             logical_kv_bytes=pairs[0]["full"]["logical_kv_bytes"])
    return dict(device="cpu", warmup_pairs=2, seed_ms=setup["seed_ns"] / 1e6,
                pack_ms=setup["pack_ns"] / 1e6, payload_bytes=sum(setup["sizes"]), cases=results)


def report(path=None, root=ROOT):
    docs, hashes = read_group(root, "qwen7b-cpu", ("native", "compact", "report"))
    check(verify(docs["native"], docs["compact"]) == docs["report"], "full report")
    comparison, sources = read_group(root, "aligned-cpu", ("aligned",))
    sources["native"] = hashes["native"]
    file = path or root / "timing-cpu/paired.jsonl"
    raw = file.read_bytes()
    if path is None:
        check(file.with_name("SHA256SUMS").read_text().splitlines()
              == [sha256(raw).hexdigest() + "  paired.jsonl"], "timing manifest")
    header, *rows = map(json.loads, raw.splitlines())
    return summarize(header, rows, docs["native"], comparison["aligned"], sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", type=Path, help="new run against the published references")
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.timings), indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, IndexError, ValueError) as exc:
        parser.error(str(exc))
