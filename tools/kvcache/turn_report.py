"""Audit paired system experiments from per-step digests, independently of torch."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median


FIELDS = ("ids", "text", "logits", "kv")
METRICS = ("ttft_ms", "wall_ms", "peak_bytes", "retained_bytes")
SHA = re.compile("[0-9a-f]{64}")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def tokens(ids, meta):
    return isinstance(ids, list) and all(type(i) is int and 0 <= i < meta["vocab"] for i in ids)


def audit_arm(arm, meta, limit):
    ids, logits, kv = arm["ids"], arm["logits"], arm["kv"]
    check(tokens(ids, meta) and 0 < len(ids) <= limit and isinstance(arm["text"], str),
          "generated tokens or text")
    if "eos" in meta:
        check(not set(ids[:-1]).intersection(meta["eos"])
              and (len(ids) == limit or ids[-1] in meta["eos"]), "EOS")
    check(isinstance(logits, list) and isinstance(kv, list)
          and len(logits) == len(kv) == len(ids) and all(map(SHA.fullmatch, logits))
          and all(isinstance(row, list) and len(row) == 2 * meta["layers"]
                  and all(map(SHA.fullmatch, row)) for row in kv), "step hashes")
    ttft, wall, peak, kept = (arm[k] for k in METRICS)
    check(all(type(t) in (float, int) and math.isfinite(t) for t in (ttft, wall))
          and 0 < ttft <= wall, "timing")
    check(type(kept) is int and kept >= 0 and
          (peak is None if meta["device"] == "cpu"
           else type(peak) is int and peak > 0 and peak >= kept),
          "memory")
    if meta["protocol"] == "tail-v1":
        gaps = arm["decode_ms"]
        check(len(gaps) == len(ids) - 1 and all(type(t) in (float, int)
              and math.isfinite(t) and t > 0 for t in gaps)
              and ttft + sum(gaps) <= wall + 1e-6, "decode intervals")


def audit_profile(data, meta):
    seed, extra, prior = meta["seed"], meta["extra"], meta["prior_id"]
    check(meta["protocol"] == "tail-v1" and meta["dtype"] == "bfloat16"
          and meta["attention"] == "sdpa" and meta["graph"] is False
          and meta["threads"] == 1 and type(meta["hits_only"]) is bool
          and type(meta["limit"]) is int and meta["limit"] > 0, "execution profile")
    check(tokens(seed, meta) and len(seed) > 1 and tokens(extra, meta) and extra
          and tokens([prior], meta) and prior not in meta["eos"]
          and len(meta["prior_hashes"]) == 1 + 2 * meta["layers"]
          and all(map(SHA.fullmatch, meta["prior_hashes"])), "prior turn")
    single = seed + [prior]
    multi = single + extra
    expected = [("single", seed, single), ("multi", seed, multi)]
    if not meta["hits_only"]:
        expected.append(("cold", [], seed))
        for i, name in ((len(seed) - 1, "partial"), (0, "miss")):
            changed = multi.copy()
            changed[i] = (seed[i] + 1) % meta["vocab"]
            expected.append((name, seed, changed))
    check([(c["name"], c["prefix"], c["prompt"]) for c in data["cases"]] == expected
          and all(c["limit"] == meta["limit"] for c in data["cases"]), "case coverage")


def first(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                None if len(a) == len(b) else min(len(a), len(b)))


def differences(full, reuse):
    diff = {}
    for key in FIELDS:
        a, b = full[key], reuse[key]
        index = first(a, b)
        if index is not None:
            diff[key] = dict(index=index)
            if key == "kv" and index < min(len(a), len(b)):
                slot = first(a[index], b[index])
                diff[key].update(layer=slot // 2, tensor="KV"[slot % 2])
    return diff


def summarize(case, meta, repeats, reference):
    trials = case["trials"]
    pairs, earliest = [], dict.fromkeys(FIELDS)
    matched = dict.fromkeys(FIELDS, 0)
    previous = None
    for i, trial in enumerate(trials):
        order = trial["order"]
        check(order in (["full", "reuse"], ["reuse", "full"]) and order != previous,
              "expected alternating AB/BA")
        previous = order
        a, b = trial["full"], trial["reuse"]
        for arm in (a, b):
            audit_arm(arm, meta, case["limit"])
        if meta["protocol"] == "tail-v1":
            unit = 4 * meta["layers"] * meta["heads"] * meta["head_dim"]
            check(a["retained_bytes"] == unit * (len(case["prompt"]) + len(a["ids"]) - 1)
                  and b["retained_bytes"] == unit * (len(case["prompt"]) + case["limit"] - 1),
                  "KV allocation")
            if case["name"] == "cold":
                check(a["ids"][0] == meta["prior_id"] and
                      [a["logits"][0], *a["kv"][0]] == meta["prior_hashes"], "cold reference")
        check(all(a[k] == reference[k] for k in FIELDS), "full reference drift")
        diff = differences(a, b)
        for key in FIELDS:
            matched[key] += key not in diff
            if key in diff and earliest[key] is None:
                earliest[key] = dict(trial=i, **diff[key])
        selected = "reuse" if case["hit"] and not diff else "full"
        check(trial["selected"] == selected, "incorrect selection")
        pairs.append(dict(trial=i, order=order, selected=selected, strict=not diff,
                          differences=diff, full={k: a[k] for k in METRICS},
                          reuse={k: b[k] for k in METRICS},
                          reuse_minus_full={k: b[k] - a[k] if a[k] is not None else None
                                            for k in METRICS}))
    # Keep every pair, including rejected trials. Take differences before the median.
    observed = {arm: {k: median(p[arm][k] for p in pairs) if pairs[0][arm][k] is not None
                      else None for k in METRICS} for arm in ("full", "reuse", "reuse_minus_full")}
    strict = sum(p["strict"] for p in pairs)
    status = "exact_hit" if case["hit"] else "no_hit"
    return dict(strict=strict, total=repeats, strict_rate=strict / repeats, matched=matched,
                status=status if strict == repeats else "rejected", first=earliest,
                observed=observed, pairs=pairs)


def verify(native, compact, *, synthetic=False):
    meta, repeats = native["meta"], native["repeats"]
    check(native["mode"] == "native" and compact["mode"] == "compact", "mode")
    check(meta.get("protocol") == ("fixture" if synthetic else "tail-v1"), "protocol")
    if not synthetic and meta["model"] == "tiny-qwen2-seed13":
        check(meta["device"] == "cpu" and meta["seed"] == [3, 4, 5, 7] and meta["extra"] == [9]
              and meta["eos"] == [] and meta["template"] == "raw-ids:one-codepoint-per-id-U+4E00"
              and (meta["layers"], meta["heads"], meta["head_dim"], meta["vocab"],
                   meta["max_length"]) == (2, 2, 8, 128, 128), "tiny model identity")
    elif not synthetic:
        from .run import CONFIG, WEIGHTS
        from .turn_bench import FILES
        check(meta["model"] == "Qwen2.5-7B-Instruct" and meta["weights"] == WEIGHTS
              and meta["config_sha256"] == CONFIG and meta["tokenizer_files"] == FILES
              and (meta["layers"], meta["heads"], meta["head_dim"], meta["vocab"])
              == (28, 4, 128, 152064) and meta["max_length"] == 32768
              and meta["eos"] == [151645, 151643]
              and meta["seed"] == [105538, 59975, 100132]
              and meta["extra"] == [37945, 100640, 1773], "7B model identity")
    check(json.dumps(meta, sort_keys=True, allow_nan=False)
          == json.dumps(compact["meta"], sort_keys=True, allow_nan=False), "metadata mismatch")
    check(meta["device"] in ("cpu", "cuda:0") and all(SHA.fullmatch(meta[k])
          for k in ("weights", "config_sha256")) and all(isinstance(meta[k], str) and meta[k]
          for k in ("model", "template", "hardware", "torch", "transformers")), "identity")
    check(all(type(meta[k]) is int and meta[k] > 0 for k in ("vocab", "layers", "heads", "head_dim"))
          and tokens(meta.get("eos", []), meta), "model geometry or EOS")
    check(type(repeats) is type(compact["repeats"]) is int and repeats == compact["repeats"] > 0,
          "repeats")
    cases, totals, references = {}, {}, {}
    for data in (native, compact):
        mode = data["mode"]
        counts = totals[mode] = dict(strict=0, total=0, hit_pairs=0, strict_hit_pairs=0)
        check(isinstance(data["cases"], list) and data["cases"], "empty cases")
        if not synthetic:
            audit_profile(data, meta)
        for case in data["cases"]:
            name, prefix, prompt = case["name"], case["prefix"], case["prompt"]
            n, limit = len(prefix), case["limit"]
            check(isinstance(name, str) and name and mode not in cases.get(name, {}),
                  "empty or duplicate case name")
            check(tokens(prefix, meta) and tokens(prompt, meta) and prompt
                  and type(limit) is int and limit > 0 and
                  ("max_length" not in meta or max(n, len(prompt) + limit) <= meta["max_length"]),
                  "invalid case input")
            hit = n if n < len(prompt) and prefix == prompt[:n] else 0
            check(type(case["hit"]) is int and case["hit"] == hit, "prefix hit")
            check(isinstance(case["trials"], list) and len(case["trials"]) == repeats,
                  "trial count")
            spec = dict(prefix=prefix, prompt=prompt, hit=hit, limit=limit)
            if mode == "native":
                cases[name] = dict(spec)
                references[name] = case["trials"][0]["full"]
            check(name in cases and all(cases[name][k] == v for k, v in spec.items()),
                  "unpaired case")
            result = cases[name][mode] = summarize(case, meta, repeats, references[name])
            counts["strict"] += result["strict"]
            counts["total"] += repeats
            if hit:
                counts["hit_pairs"] += repeats
                counts["strict_hit_pairs"] += result["strict"]
    check(len(cases) == len(compact["cases"]), "missing compact cases")
    return dict(scope="system_only", meta=meta, repeats=repeats, totals=totals, cases=cases,
                all_exact=all(c["strict"] == c["total"] for c in totals.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("compact", type=Path)
    parser.add_argument("--require-exact", action="store_true")
    parser.add_argument("--require-7b", action="store_true", help="reject micro fixtures")
    args = parser.parse_args(argv)
    try:
        report = verify(*(json.loads(p.read_text(encoding="utf-8"))
                          for p in (args.native, args.compact)))
        if args.require_7b:
            check(report["meta"]["model"] == "Qwen2.5-7B-Instruct", "expected 7B run")
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, IndexError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    return int(args.require_exact and not report["all_exact"])


if __name__ == "__main__":
    raise SystemExit(main())
