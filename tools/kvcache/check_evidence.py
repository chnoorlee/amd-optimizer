"""Recompute the published CPU comparisons with the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path

from .turn_report import SHA, check, differences, first, tokens, verify


def read_group(root, name, files):
    folder = root / name
    contents = {k: (folder / f"{k}.json").read_bytes() for k in files}
    hashes = {k: hashlib.sha256(b).hexdigest() for k, b in contents.items()}
    manifest = [f"{hashes[k]}  {k}.json" for k in sorted(files)]
    check((folder / "SHA256SUMS").read_text().splitlines() == manifest, name + " manifest")
    return {k: json.loads(b) for k, b in contents.items()}, hashes


def check_cross(raw, cross):
    prior = raw["meta"]["prior_hashes"][1:]
    check(cross["mode"] == "native", "cross mode")
    for case in raw["cases"]:
        item = cross["cases"][case["name"]]
        rows = item["rows"]
        check(set(rows) == {"full_dynamic", "full_tail", "split_dynamic", "split_tail"},
              "missing comparison")
        for key, row in rows.items():
            split = key.startswith("split_")
            arm = "reuse" if split else "full"
            ref = case["trials"][0][arm]
            check(all(not differences(trial[arm], row) for trial in case["trials"]),
                  "cache comparison")
            start = case["hit"] if split else 0
            check(row["inputs"] == [case["prompt"][start:]] + [[i] for i in ref["ids"][:-1]],
                  "continuation inputs")
            change = first(prior, row["prefix_kv"])
            check(len(row["prefix_kv"]) == len(prior) and all(map(SHA.fullmatch, row["prefix_kv"]))
                  and change == row["prefix_first_changed_slot"]
                  and (not split or change is None), "previous turn")
        expected = {f"{a}_vs_{b}": differences(rows[a], rows[b]) for a, b in (
            ("full_dynamic", "full_tail"), ("split_dynamic", "split_tail"),
            ("full_dynamic", "split_dynamic"), ("full_dynamic", "split_tail"))}
        check(expected == item["differences"], "cross differences")


def check_aligned(raw, doc):
    meta = raw["meta"]
    slots = 2 * meta["layers"]
    n = meta["heads"] * meta["head_dim"]
    check(doc["mode"] == "native" and doc["reused_positions"] == 1
          and len(doc["hashes"]) == slots and all(map(SHA.fullmatch, doc["hashes"]))
          and len(doc["sizes"]) == slots and sum(doc["sizes"]) == doc["payload_bytes"]
          and all(type(x) is int and 1 + 3 * n // 2 <= x <= 2 * n for x in doc["sizes"]),
          "retained first position")
    passed = dict(ordinary=0, aligned=0)
    for case in raw["cases"]:
        rows = doc["cases"][case["name"]]
        check(set(rows) == set(passed), "missing first-position comparison")
        for mode, row in rows.items():
            ids = row["ids"]
            check(tokens(ids, meta) and 0 < len(ids) <= case["limit"]
                  and (len(ids) == case["limit"] or ids[-1] in meta["eos"])
                  and not set(ids[:-1]).intersection(meta["eos"])
                  and isinstance(row["text"], str)
                  and len(row["kv"]) == len(row["logits"]) == len(ids)
                  and all(map(SHA.fullmatch, row["logits"]))
                  and all(len(kv) == slots and all(map(SHA.fullmatch, kv)) for kv in row["kv"]),
                  "invalid first-position output")
            diff = differences(case["trials"][0]["full"], row)
            check(row["differences"] == diff and row["selected"] == ("full" if diff else "candidate"),
                  "first-position decision")
            passed[mode] += not diff
    return passed


def check_layer(doc, source):
    names = {"input_layernorm", "post_attention_layernorm", "block.output", "mlp.gate_proj",
             "mlp.up_proj", "mlp.down_proj.input", "mlp.down_proj", "self_attn.o_proj.input",
             "self_attn.o_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"}
    for case in source["cases"]:
        groups = doc["changed_elements_by_token"][case["name"]]
        check(set(groups) == {"full_tail", "dynamic", "tail", "tail_vs_dynamic", "one_less"},
              "layer groups")
        for rows in groups.values():
            check(set(rows) == names and all(len(row) == len(case["prompt"]) and
                  all(type(n) is int and n >= 0 for n in row) for row in rows.values()),
                  "layer counters")
        check(groups["dynamic"] == groups["tail"], "layer discrepancy")
        for key in ("full_tail", "tail_vs_dynamic"):
            check(not any(any(row) for row in groups[key].values()), "layer cache control")


def check_pack(raw, packed):
    meta = raw["meta"]
    controls = {c["name"]: c for c in raw["cases"]}
    check(set(packed["cases"]) == {"seed", "single", "multi"}, "packed cases")
    results = {}
    for name, record in packed["cases"].items():
        if name == "seed":
            n, hashes = len(meta["seed"]), meta["prior_hashes"][1:]
            control = controls["single"]["trials"][0]["reuse"]
            step, token = 0, meta["prior_id"]
        else:
            case = controls[name]
            control = case["trials"][0]["full"]
            n, hashes = len(case["prompt"]), control["kv"][0]
            step, token = 1, control["ids"][0]
        check(record["shape"] == [1, meta["heads"], n, meta["head_dim"]], "packed geometry")
        check(record["restored_sha256"] == hashes, "restored KV")
        check(record["continuation"] == dict(input_id=token, step=step,
              output_id=control["ids"][step], logits=control["logits"][step],
              kv=control["kv"][step]), "restored continuation")
        unit = n * meta["heads"] * meta["head_dim"]
        sizes = record["sizes"]
        minimum = 1 + unit * 3 // 2
        check(len(sizes) == 2 * meta["layers"] and all(
            type(x) is int and minimum <= x <= unit * 2 for x in sizes), "packed lengths")
        verbatim = sizes.count(unit * 2)
        raw_bytes = unit * 2 * len(sizes)
        check(all(type(record[k]) is int and record[k] >= 0 for k in (
            "raw_python_wrapper_bytes", "python_wrapper_bytes",
            "encode_observed_peak", "decode_observed_peak")), "memory observations")
        check(record["raw_bytes"] == raw_bytes and record["stored_bytes"] == sum(sizes)
              and record["verbatim_tensors"] == verbatim
              and record["base_bytes"] == len(sizes) - verbatim
              and record["exception_bytes"] == sum(x - minimum for x in sizes if x < unit * 2)
              and min(record["encode_observed_peak"], record["decode_observed_peak"]) >= raw_bytes,
              "storage accounting")
        results[name] = dict(raw=raw_bytes, packed=sum(sizes), saved_pct=round(
            100 * (1 - sum(sizes) / raw_bytes), 3))
    return results


def validate(root):
    summary = {}
    for group in ("tiny-cpu", "qwen7b-cpu"):
        docs, hashes = read_group(root, group, ("native", "compact", "report"))
        report = verify(docs["native"], docs["compact"])
        check(report == docs["report"] and report["meta"]["device"] == "cpu", group)
        check(report["meta"]["model"] == ("tiny-qwen2-seed13" if group == "tiny-cpu"
              else "Qwen2.5-7B-Instruct"), "wrong model")
        summary[group] = report["totals"]
    layers, _ = read_group(root, "layer-cpu", ("native", "compact"))
    for mode, doc in layers.items():
        check(doc["mode"] == mode and doc["raw_sha256"] == hashes[mode], "layer source")
        check_layer(doc, docs[mode])
    cross = read_group(root, "cross-cpu", ("cross",))[0]["cross"]
    packed = read_group(root, "pack-cpu", ("pack",))[0]["pack"]
    aligned = read_group(root, "aligned-cpu", ("aligned",))[0]["aligned"]
    check(cross["raw_sha256"] == packed["raw_sha256"] == aligned["raw_sha256"]
          == hashes["native"], "source")
    check(set(cross["cases"]) == set(aligned["cases"]) == {"single", "multi"}, "coverage")
    check_cross(docs["native"], cross)
    summary["restored"] = check_pack(docs["native"], packed)
    summary["first_position_passes"] = check_aligned(docs["native"], aligned)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).with_name("evidence"))
    args = parser.parse_args()
    try:
        print(json.dumps(validate(args.root), indent=2))
    except (OSError, KeyError, TypeError, IndexError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
